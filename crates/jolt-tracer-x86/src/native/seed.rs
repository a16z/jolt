use std::iter::Peekable;
use std::mem::MaybeUninit;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, Builder};

use common::constants::REGISTER_COUNT;
use jolt_program::execution::{RamAddressBounds, TraceError};
use jolt_riscv::{JoltInstructionRow, JoltTraceRow};

use super::compile::CompiledProgram;
use super::state::{ExitReason, GuestState, Observation, ADVICE_SLOTS};

const WINDOW_ROWS: usize = 1 << 18;
const BLOCK_ROWS: usize = 1 << 13;

struct Window {
    registers: [u64; REGISTER_COUNT as usize],
    pc: u64,
    seeds: Vec<u64>,
    rows: usize,
    exit: u64,
}

type Job<'a> = (Window, &'a mut [MaybeUninit<JoltTraceRow>]);

pub(super) struct Replay<'a> {
    compiled: &'a CompiledProgram,
    bytecode: &'a [JoltInstructionRow],
}

impl<'a> Replay<'a> {
    pub(super) fn new(compiled: &'a CompiledProgram, bytecode: &'a [JoltInstructionRow]) -> Self {
        Self { compiled, bytecode }
    }

    pub(super) fn record(
        &self,
        guest: &mut GuestState,
        rows: &mut Vec<JoltTraceRow>,
    ) -> Result<RamAddressBounds, TraceError> {
        let (recycle, free) = mpsc::channel();
        let mut windows = std::iter::from_fn(|| {
            if guest.exit != ExitReason::Running as u64 && guest.exit != ExitReason::Paused as u64 {
                return None;
            }
            self.capture(guest, &free).transpose()
        })
        .peekable();

        // The previous allocation is only a hint. If this guest outgrows it
        // (including the first call), keep the remaining logs until we know
        // the exact length. All writers must finish before a reallocation.
        let mut bounds = self.fill(rows, &mut windows, &recycle)?;
        if windows.peek().is_some() {
            let tail = windows.collect::<Result<Vec<_>, _>>()?;
            // The owner reports a fault or stall from the exit. Reserving the
            // whole trace first could replace that error with an allocation
            // failure.
            if guest.exit != ExitReason::HaltedSuccess as u64
                && guest.exit != ExitReason::HaltedPanic as u64
            {
                return Ok(bounds);
            }
            rows.try_reserve_exact(guest.trace_len as usize - rows.len())
                .map_err(|_| TraceError::Backend("unable to allocate trace rows"))?;
            let mut windows = tail.into_iter().map(Ok).peekable();
            bounds = bounds.merge(self.fill(rows, &mut windows, &recycle)?);
        }
        Ok(bounds)
    }

    fn capture(
        &self,
        guest: &mut GuestState,
        free: &Receiver<Vec<u64>>,
    ) -> Result<Option<Window>, TraceError> {
        let first = guest.trace_len;
        let pc = guest.pc;
        let registers = guest.x;
        let mut seeds = free
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(WINDOW_ROWS + self.compiled.max_group_rows));
        seeds.clear();
        let slots = seeds.spare_capacity_mut().as_mut_ptr_range();
        let start = slots.start.cast::<u64>();
        guest.seed_cursor = start;
        guest.seed_end = slots.end.cast();
        guest.exit = ExitReason::Running as u64;
        guest.row_limit = first + WINDOW_ROWS as u64;
        self.compiled.run_seed(guest)?;
        let exit = guest.exit;
        if exit != ExitReason::Paused as u64
            && exit != ExitReason::HaltedSuccess as u64
            && exit != ExitReason::HaltedPanic as u64
        {
            // The owner of the machine reports the original execution error.
            return Ok(None);
        }
        let rows = (guest.trace_len - first) as usize;
        let used = (guest.seed_cursor as usize - start as usize) / size_of::<u64>();
        if rows == 0 || used > seeds.capacity() {
            return Err(TraceError::Backend("invalid seed window"));
        }
        // SAFETY: seed_append checks the end before each store, advances
        // once per initialized u64, and publishes its cursor on exit.
        unsafe {
            seeds.set_len(used);
        }
        Ok(Some(Window {
            registers,
            pc,
            seeds,
            rows,
            exit,
        }))
    }

    fn fill(
        &self,
        rows: &mut Vec<JoltTraceRow>,
        windows: &mut Peekable<impl Iterator<Item = Result<Window, TraceError>>>,
        recycle: &Sender<Vec<u64>>,
    ) -> Result<RamAddressBounds, TraceError> {
        let capacity = rows.capacity();
        let mut remaining = rows.spare_capacity_mut();
        let mut workers = thread::available_parallelism()
            .map_or(1, usize::from)
            .saturating_sub(1)
            .clamp(1, 24);
        let bounds = thread::scope(|scope| {
            let mut sends = Vec::new();
            let mut handles = Vec::new();
            let mut next = 0;
            let mut bounds = RamAddressBounds::default();
            let mut local = Vec::new();
            let mut stopped = false;
            while let Some(window) =
                windows.next_if(|w| w.as_ref().map_or(true, |w| w.rows <= remaining.len()))
            {
                let window = window?;
                let Some(dst) = remaining.split_off_mut(..window.rows) else {
                    return Err(TraceError::Backend("short replay destination"));
                };
                let remote =
                    workers > 1 && (!sends.is_empty() || window.exit == ExitReason::Paused as u64);
                if remote && sends.len() < workers {
                    let (tx, rx) = mpsc::sync_channel::<Job>(1);
                    let spawned = Builder::new().spawn_scoped(scope, move || {
                        let mut scratch = Vec::new();
                        let mut bounds = RamAddressBounds::default();
                        for (window, dst) in rx {
                            bounds = bounds.merge(self.write(&window, dst, &mut scratch)?);
                            let _ = recycle.send(window.seeds);
                        }
                        Ok::<_, TraceError>(bounds)
                    });
                    if let Ok(handle) = spawned {
                        sends.push(tx);
                        handles.push(handle);
                    } else {
                        // Out of threads: keep the workers already running,
                        // or replay here if there are none.
                        workers = sends.len().max(1);
                        next = 0;
                    }
                }
                if !remote || workers == 1 {
                    bounds = bounds.merge(self.write(&window, dst, &mut local)?);
                    let _ = recycle.send(window.seeds);
                    continue;
                }
                // A send fails only after its worker failed; the join reports why.
                if sends[next].send((window, dst)).is_err() {
                    stopped = true;
                    break;
                }
                next = (next + 1) % workers;
            }
            drop(sends);
            let mut failure = None;
            for handle in handles {
                let error = match handle.join() {
                    Ok(Ok(worker)) => {
                        bounds = bounds.merge(worker);
                        continue;
                    }
                    Ok(Err(error)) => error,
                    Err(_) => TraceError::Backend("replay worker panicked"),
                };
                if failure.is_none() {
                    failure = Some(error);
                }
            }
            match failure {
                Some(error) => Err(error),
                None if stopped => Err(TraceError::Backend("replay worker stopped")),
                None => Ok(bounds),
            }
        })?;
        let written = capacity - remaining.len();
        // SAFETY: each disjoint slice was filled by write and all workers
        // joined successfully. On any error the old length is unchanged.
        unsafe {
            rows.set_len(written);
        }
        Ok(bounds)
    }

    fn write(
        &self,
        window: &Window,
        out: &mut [MaybeUninit<JoltTraceRow>],
        scratch: &mut Vec<Observation>,
    ) -> Result<RamAddressBounds, TraceError> {
        let slots = out.len().min(BLOCK_ROWS) + self.compiled.max_group_rows;
        if scratch.len() < slots {
            scratch.resize(slots, Observation::default());
        }
        let obs = scratch.as_mut_ptr_range();
        let log = window.seeds.as_ptr_range();
        // Replay reads only registers and the seed log. Emission routes any
        // helper call to the divergence exit before dereferencing host state.
        let mut guest = Box::new(GuestState {
            x: window.registers,
            pc: window.pc,
            trace_len: 0,
            exit: ExitReason::Running as u64,
            fault_addr: 0,
            mem_base: 0,
            mem_size: 0,
            high_water: 0,
            host: core::ptr::null_mut(),
            advice_slots: [0; ADVICE_SLOTS],
            advice_jobs: core::ptr::null(),
            row_limit: 0,
            obs_cursor: obs.start,
            obs_end: obs.end,
            canary_offset: 0,
            seed_cursor: log.start.cast_mut(),
            seed_end: log.end.cast_mut(),
        });
        let mut bounds = RamAddressBounds::default();
        let mut done = 0;
        while done < out.len() {
            guest.row_limit = (done + BLOCK_ROWS).min(out.len()) as u64;
            guest.obs_cursor = obs.start;
            guest.exit = ExitReason::Running as u64;
            self.compiled.run_replay(&mut guest)?;
            let end = guest.trace_len as usize;
            let recorded =
                (guest.obs_cursor as usize - obs.start as usize) / size_of::<Observation>();
            if end <= done
                || end > out.len()
                || recorded != end - done
                || (end < out.len() && guest.exit != ExitReason::Paused as u64)
            {
                return Err(TraceError::Backend("replay diverged within a seed window"));
            }
            for (slot, observation) in out[done..end].iter_mut().zip(&scratch[..recorded]) {
                let (row, address) = observation.row(self.bytecode, self.compiled.pc_map())?;
                bounds.observe(address);
                let _ = slot.write(row);
            }
            done = end;
        }
        if guest.exit != window.exit || guest.seed_cursor != guest.seed_end {
            return Err(TraceError::Backend("replay diverged at a window boundary"));
        }
        Ok(bounds)
    }
}
