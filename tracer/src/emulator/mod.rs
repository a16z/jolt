const TEST_MEMORY_CAPACITY: u64 = DEFAULT_HEAP_SIZE;

extern crate fnv;

use crate::instruction::Cycle;

#[cfg(feature = "std")]
use self::fnv::FnvHashMap;
#[cfg(not(feature = "std"))]
use alloc::collections::btree_map::BTreeMap as FnvHashMap;

#[cfg(not(feature = "std"))]
use alloc::{
    boxed::Box,
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};

pub mod cpu;
pub mod decode_cache;
pub mod default_terminal;
pub mod elf_analyzer;
pub mod host_io;
pub mod io_gap;
pub mod memory;
pub mod mmu;
pub mod terminal;

use self::cpu::{Cpu, HaltKind};
use self::elf_analyzer::ElfAnalyzer;
use self::mmu::CodeGuard;
use self::terminal::Terminal;

use common::constants::{DEFAULT_HEAP_SIZE, RAM_START_ADDRESS};
use common::jolt_device::JoltDevice;
use jolt_program::execution::TraceError;
use jolt_riscv::JoltInstructionProfile;
#[cfg(not(feature = "field-inline"))]
use jolt_riscv::RV64IMAC_JOLT_ALL_INLINES;
#[cfg(feature = "field-inline")]
use jolt_riscv::RV64IMAC_JOLT_FIELD_INLINE;
use std::io::Write;
use std::path::Path;

const FAILURE_ENDCODE: u64 = 1;

/// The address of the `tohost` symbol by which the tracer recognizes a
/// riscv-tests ELF: present and nonzero. Any other ELF is a Jolt guest.
pub fn tohost_address(symbols: &FnvHashMap<String, u64>) -> Option<u64> {
    symbols
        .get("tohost")
        .copied()
        .filter(|&address| address != 0)
}

/// The instruction profile the tracer decodes a guest ELF under.
#[cfg(not(feature = "field-inline"))]
pub const GUEST_PROFILE: JoltInstructionProfile = RV64IMAC_JOLT_ALL_INLINES;
#[cfg(feature = "field-inline")]
pub const GUEST_PROFILE: JoltInstructionProfile = RV64IMAC_JOLT_FIELD_INLINE;

/// Returns `payload >> 1` only for an HTIF syscall-proxy exit command:
/// device (bits 63..56) and command (bits 55..48) must both be zero, and
/// bit 0 of the 48-bit payload must be set. Other words have no endcode.
pub fn decode_htif_exit(value: u64) -> Option<u64> {
    let device = (value >> 56) & 0xFF;
    let command = (value >> 48) & 0xFF;
    let payload = value & 0xFFFF_FFFF_FFFF;
    (device == 0 && command == 0 && payload & 1 == 1).then_some(payload >> 1)
}

#[derive(Clone, Debug)]
pub struct Emulator {
    pub elf_path: Option<std::path::PathBuf>,

    cpu: Cpu,

    symbol_map: FnvHashMap<String, u64>,

    /// [`riscv-tests`](https://github.com/riscv/riscv-tests) program specific
    /// properties. Whether the program set by `setup_program()` is
    /// [`riscv-tests`](https://github.com/riscv/riscv-tests) program.
    is_test: bool,

    /// [`riscv-tests`](https://github.com/riscv/riscv-tests) specific properties.
    /// The address where data will be sent to terminal
    pub tohost_addr: u64,

    /// In RISC-V testing, signatures are memory-stored execution results. They're
    /// used to compare a processor's behavior against a trusted reference model
    /// (like SAIL or Spike) to ensure correct and compliant operation.
    /// The address where the signature region begins
    pub begin_signature_addr: u64,

    /// The address where the signature region ends
    pub end_signature_addr: u64,
}

impl Emulator {
    /// Creates a new `Emulator`. [`Terminal`](terminal/trait.Terminal.html)
    /// is internally used for transferring input/output data to/from `Emulator`.
    ///
    /// # Arguments
    /// * `terminal`
    pub fn new(terminal: Box<dyn Terminal>) -> Self {
        Self {
            cpu: Cpu::new(terminal),

            symbol_map: FnvHashMap::default(),
            elf_path: None,

            is_test: false,
            tohost_addr: 0, // assuming tohost_addr is non-zero if exists
            begin_signature_addr: 0,
            end_signature_addr: 0,
        }
    }

    pub fn set_advice_tape(&mut self, tape: cpu::AdviceTape) {
        self.cpu.advice_tape = tape;
    }

    /// Take ownership of the advice tape, replacing it with an empty one
    pub fn take_advice_tape(&mut self) -> cpu::AdviceTape {
        std::mem::take(&mut self.cpu.advice_tape)
    }

    /// Takes the run's device with its public panic bit set from the halt
    /// that ended the run: the bit claims a failure halt (EBREAK), and no
    /// guest memory backs it.
    #[expect(
        clippy::expect_used,
        reason = "create_emulator installs the device before any run"
    )]
    pub(crate) fn take_jolt_device(&mut self) -> JoltDevice {
        let panicked = self.cpu.halted() == Some(HaltKind::Panic);
        let mut device = self
            .cpu
            .get_mut_mmu()
            .jolt_device
            .take()
            .expect("JoltDevice was not initialized");
        device.panic = panicked;
        device
    }

    /// Method for running [`riscv-tests`](https://github.com/riscv/riscv-tests) program.
    ///
    /// Returns the termination code:
    /// * `0` for a Jolt guest that ends at `jolt.success`;
    /// * `1` for a guest that halts at `ebreak`, Jolt's failure halt;
    /// * `payload >> 1` for an HTIF exit command (device 0, command 0,
    ///   payload bit 0 set): `0` for RVMODEL_HALT_PASS, `1` for ACT4's
    ///   RVMODEL_HALT_FAIL, the failing test number for riscv-tests;
    /// * `0` for a PC stall in a test ELF (one that defines `tohost`) with
    ///   `tohost` untouched;
    /// * `1` for a PC stall after any other non-zero `tohost` write, such as a
    ///   non-zero command or device byte;
    /// * `1` for a PC stall in an ELF without a `tohost` symbol: such an ELF
    ///   is a Jolt guest, whose run must end at a halt (`TraceError::EndedWithoutHalt`).
    ///
    /// Callers typically collapse this to 0/1 for the OS exit status; see
    /// `tracer/src/main.rs`.
    pub fn run_test(&mut self, trace: bool, disassemble: bool) -> u64 {
        #[cfg(feature = "std")]
        tracing::info!("This elf file seems like a riscv-tests elf file. Running in test mode.");
        let mut cycle_count = 0;
        loop {
            if let Some(halt) = self.cpu.halted() {
                return match halt {
                    HaltKind::Success => {
                        tracing::info!(
                            "Program exited successfully (code 0) after {cycle_count} cycles"
                        );
                        0
                    }
                    HaltKind::Panic => {
                        tracing::error!(
                            "Program halted at ebreak (abnormal end) after {cycle_count} cycles"
                        );
                        FAILURE_ENDCODE
                    }
                };
            }

            if disassemble {
                let disas = self.cpu.disassemble_next_instruction();
                println!("core   0: {disas}");
            }

            // A test ELF halts by writing an HTIF exit command to `tohost`,
            // which the check after each tick below catches; it may also spin
            // with `tohost` untouched. A test ELF that spins after writing any
            // other non-zero value there tried to halt with a command this
            // emulator does not recognize, so its outcome is unknown and must
            // not read as a pass. An ELF without `tohost` is a Jolt guest,
            // which must end at a halt instead.
            if self.cpu.has_stalled() {
                if self.tohost_addr == 0 {
                    let pc = self.cpu.read_pc();
                    tracing::error!("{}", TraceError::EndedWithoutHalt { pc });
                    return FAILURE_ENDCODE;
                }
                let tohost_value = self.cpu.get_mut_mmu().load_doubleword_raw(self.tohost_addr);
                if tohost_value != 0 {
                    tracing::error!(
                        "Program stalled after writing {tohost_value:#x} to tohost, \
                         which is not an HTIF exit command"
                    );
                    return FAILURE_ENDCODE;
                }
                tracing::info!("Program exited successfully (code 0) after {cycle_count} cycles");
                return 0;
            }

            let mut traces = if trace { Some(Vec::new()) } else { None };
            self.tick(traces.as_mut());
            cycle_count += 1;

            if self.tohost_addr != 0 {
                let tohost_value = self.cpu.get_mut_mmu().load_doubleword_raw(self.tohost_addr);
                if let Some(endcode) = decode_htif_exit(tohost_value) {
                    match endcode {
                        0 => tracing::info!("Test Passed with {endcode:X}\n"),
                        _ => tracing::error!("Test Failed with {endcode:X}\n"),
                    };
                    return endcode;
                }
            }
        }
    }

    pub fn tick(&mut self, trace: Option<&mut Vec<Cycle>>) {
        self.cpu.tick(trace)
    }

    /// This enables usage of addr2line to find debug info embedded in the binary
    pub fn set_elf_path(&mut self, elf_path: &Path) {
        if elf_path.exists() {
            self.elf_path = Some(elf_path.to_path_buf());
        }
    }

    /// Sets up program run by the program. This method analyzes the passed content
    /// and configure CPU properly. If the passed contend doesn't seem ELF file,
    /// it panics. This method is expected to be called only once.
    ///
    /// An ELF that is not a riscv-tests ELF ([`tohost_address`]) is a Jolt
    /// guest, whose `JoltDevice` sizes its RAM: attach the device first, as
    /// [`crate::create_emulator`] does, or this panics.
    ///
    /// # Arguments
    /// * `data` Program binary
    #[expect(
        clippy::expect_used,
        reason = "like protect_code, setup has no error path: a Jolt guest's missing device is a caller bug"
    )]
    pub fn setup_program(&mut self, data: &[u8]) {
        let analyzer = ElfAnalyzer::new(data);

        if !analyzer.validate() {
            panic!("This file does not seem ELF file");
        }

        let header = analyzer.read_header();
        let section_headers = analyzer.read_section_headers(&header);

        // Load every section that has file contents, whatever its type:
        // `jolt_program::image::decode_elf` puts the same ones in the initial
        // RAM that preprocessing commits to.
        const SHT_NOBITS: u32 = 8;
        let program_data_section_headers: Vec<_> = section_headers
            .iter()
            .filter(|header| header.sh_type != SHT_NOBITS)
            .collect();

        self.symbol_map
            .extend(analyzer.read_symbol_map(&header, &section_headers));

        // Find tohost, begin_signature, and end_signature addresses from symbol map since they are all global labels
        self.tohost_addr = tohost_address(&self.symbol_map).unwrap_or(0);
        self.begin_signature_addr = self.symbol_map.get("begin_signature").copied().unwrap_or(0);
        self.end_signature_addr = self.symbol_map.get("end_signature").copied().unwrap_or(0);

        assert_eq!(header.e_width, 64, "tracer only supports RV64 ELF inputs");

        // The backing's end is the interpreter's only RAM access bound, so a
        // layout's RAM domain caps it in either mode.
        let layout_ram_size = self
            .cpu
            .get_mut_mmu()
            .jolt_device
            .as_ref()
            .map(|jolt_device| {
                jolt_device
                    .memory_layout
                    .ram_size()
                    .unwrap_or_else(|error| panic!("{error}"))
            });
        let memory_capacity = if self.tohost_addr != 0 {
            // WARNING: a `tohost` symbol is how riscv-tests ELFs are
            // recognized; a Jolt guest built by a foreign toolchain that
            // defines one silently loses its layout's RAM past the
            // riscv-tests capacity.
            #[cfg(feature = "std")]
            if layout_ram_size.is_some_and(|size| size > TEST_MEMORY_CAPACITY) {
                tracing::warn!(
                    "ELF defines a `tohost` symbol, so the tracer is entering riscv-tests mode: \
                    emulator memory is capped at the riscv-tests test capacity, below the RAM of \
                    the Jolt memory layout. If this is a Jolt guest, do not emit a `tohost` \
                    symbol."
                );
            }
            self.is_test = true;
            layout_ram_size.map_or(TEST_MEMORY_CAPACITY, |size| size.min(TEST_MEMORY_CAPACITY))
        } else {
            self.is_test = false;
            layout_ram_size
                .expect("a Jolt guest's JoltDevice must be attached before setup_program")
        };
        self.cpu.get_mut_mmu().init_memory(memory_capacity);

        for header in &program_data_section_headers {
            let sh_addr = header.sh_addr;
            let sh_offset = header.sh_offset as usize;
            let sh_size = header.sh_size as usize;
            if sh_addr >= RAM_START_ADDRESS && sh_offset > 0 && sh_size > 0 {
                for j in 0..sh_size {
                    self.cpu
                        .get_mut_mmu()
                        .setup_bytecode(sh_addr + j as u64, analyzer.read_byte(sh_offset + j));
                }
            }
        }

        // Cover the executable sections with the pre-decoded instruction
        // cache. (Initialized after the section copy so the setup stores don't
        // walk the invalidation path.)
        const SHF_EXECINSTR: u64 = 0x4;
        let mut text_base = u64::MAX;
        let mut text_end = 0;
        for header in &program_data_section_headers {
            if header.sh_flags & SHF_EXECINSTR != 0
                && header.sh_addr >= RAM_START_ADDRESS
                && header.sh_size > 0
            {
                text_base = text_base.min(header.sh_addr);
                text_end = text_end.max(header.sh_addr + header.sh_size);
            }
        }
        if text_base < text_end {
            self.cpu
                .get_mut_mmu()
                .init_decode_cache(text_base, text_end);
        }

        self.cpu.update_pc(header.e_entry);
    }

    /// Guards the code of `elf_contents`: a store that changes a doubleword of
    /// its code region, from its first source instruction through its last,
    /// faults, and so does a fetch at an address that starts no decoded source
    /// instruction. Install the `JoltDevice` first, since its `lowest_address`
    /// anchors the word indices.
    #[expect(
        clippy::expect_used,
        reason = "no error path, like create_emulator on over-long I/O: it panics without a JoltDevice or on a program image jolt-program rejects"
    )]
    pub fn protect_code(&mut self, elf_contents: &[u8]) {
        let image = jolt_program::image::decode_elf(elf_contents, GUEST_PROFILE)
            .expect("program ELF decoding failed");
        let mmu = self.cpu.get_mut_mmu();
        let jolt_device = mmu.jolt_device.as_ref().expect("JoltDevice not set");
        let sources: Vec<(u64, bool)> = image
            .instructions
            .iter()
            .map(|instruction| {
                let row = instruction.row();
                (row.address as u64, row.is_compressed)
            })
            .collect();
        mmu.code_guard = Some(
            CodeGuard::new(&sources, jolt_device.memory_layout.get_lowest_address())
                .expect("decoded code region is valid"),
        );
    }

    pub fn get_cpu(&self) -> &Cpu {
        &self.cpu
    }

    pub fn get_mut_cpu(&mut self) -> &mut Cpu {
        &mut self.cpu
    }

    /// Returns a virtual address corresponding to symbol strings
    ///
    /// # Arguments
    /// * `s` Symbol strings
    pub fn get_address_of_symbol(&self, s: &String) -> Option<u64> {
        self.symbol_map.get(s).copied()
    }

    /// Writes the signature region to a writer with specified granularity.
    /// Each word of the signature is written as a hexadecimal string representation.
    ///
    /// # Arguments
    /// * `writer` - Any type that implements Write trait
    /// * `granularity` - Number of bytes to write per line (must be a power of 2)
    ///
    /// # Returns
    /// * `Result<(), std::io::Error>` - Ok if successful, Err if write operations fail
    pub fn write_signature<W: Write>(
        &mut self,
        writer: &mut W,
        granularity: usize,
    ) -> std::io::Result<()> {
        if self.begin_signature_addr == 0 || self.end_signature_addr == 0 {
            return Ok(());
        }

        let sig_len = (self.end_signature_addr - self.begin_signature_addr) as usize;

        for i in (0..sig_len).step_by(granularity) {
            // Write bytes in big-endian order
            for j in (0..granularity).rev() {
                let byte = if i + j < sig_len {
                    self.cpu
                        .get_mut_mmu()
                        .load_raw(self.begin_signature_addr + (i + j) as u64)
                } else {
                    0
                };
                write!(writer, "{byte:02x}")?;
            }
            writeln!(writer)?;
        }

        Ok(())
    }
}

impl Emulator {
    pub fn save_state_with_empty_memory(&self) -> Emulator {
        Emulator {
            elf_path: self.elf_path.clone(),
            cpu: self.cpu.save_state_with_empty_memory(),
            symbol_map: self.symbol_map.clone(),
            is_test: self.is_test,
            tohost_addr: self.tohost_addr,
            begin_signature_addr: self.begin_signature_addr,
            end_signature_addr: self.end_signature_addr,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::elf_analyzer::test_elf::{build_elf64, StrtabOrder, TestSymbol};
    use super::*;
    use crate::emulator::default_terminal::DefaultTerminal;
    use common::jolt_device::MemoryConfig;
    use jolt_riscv::JOLT_SUCCESS_WORD;

    const TOHOST_ADDR: u64 = 0x8000_3000;

    fn tohost_symbols() -> Vec<TestSymbol> {
        vec![
            TestSymbol {
                name: "_start",
                value: 0x8000_0000,
                info: 0x12,
                size: 24,
            },
            TestSymbol {
                name: "tohost",
                value: TOHOST_ADDR,
                info: 0x10,
                size: 8,
            },
        ]
    }

    /// A guest that writes `value` to `tohost` and then spins:
    ///     addi x5, x0, <value> ; lui/slli/srli builds x6 = 0x80003000 ;
    ///     sd x5, 0(x6) ; j .
    fn tohost_program(value: u32) -> Vec<u32> {
        assert!(value < 2048);
        vec![
            (value << 20) | (5 << 7) | 0x13, // addi x5, x0, value
            0x8000_3337,                     // lui  x6, 0x80003
            0x0203_1313,                     // slli x6, x6, 32
            0x0203_5313,                     // srli x6, x6, 32
            0x0053_3023,                     // sd   x5, 0(x6)
            0x0000_006f,                     // jal  x0, 0
        ]
    }

    fn emulator_with(text: &[u32], symbols: &[TestSymbol], order: StrtabOrder) -> Emulator {
        let elf = build_elf64(text, symbols, order);
        let mut emulator = Emulator::new(Box::new(DefaultTerminal::default()));
        emulator.setup_program(&elf);
        emulator
    }

    #[test]
    fn setup_program_loads_text_finds_symbols_and_sets_the_entry_point() {
        let emulator = emulator_with(&tohost_program(5), &tohost_symbols(), StrtabOrder::GnuLd);
        assert_eq!(emulator.get_cpu().read_pc(), 0x8000_0000);
        assert_eq!(emulator.tohost_addr, TOHOST_ADDR);
        assert_eq!(
            emulator.get_address_of_symbol(&"_start".to_string()),
            Some(0x8000_0000)
        );
        assert_eq!(
            emulator.get_address_of_symbol(&"nonexistent".to_string()),
            None
        );
    }

    /// A `tohost` ELF traced with a device keeps the test capacity only up to
    /// the layout's RAM domain, whose end still bounds every RAM access.
    #[test]
    fn riscv_tests_mode_backs_no_ram_past_the_layout_domain() {
        // The 1280 bytes from the lowest address, RAM_START_ADDRESS - 64, to
        // `heap_end`, RAM_START_ADDRESS + 1216, pad to a 256-word domain
        // ending at RAM_START_ADDRESS + 1984.
        let device = JoltDevice::new(&MemoryConfig {
            max_input_size: 16,
            max_output_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 0,
            heap_size: 64,
            program_size: Some(1024),
        });
        let mut emulator = Emulator::new(Box::new(DefaultTerminal::default()));
        emulator.get_mut_cpu().get_mut_mmu().jolt_device = Some(device);
        emulator.setup_program(&build_elf64(
            &tohost_program(5),
            &tohost_symbols(),
            StrtabOrder::GnuLd,
        ));
        let memory = &emulator.get_cpu().mmu.memory;
        assert!(memory.validate_address(RAM_START_ADDRESS + 1976));
        assert!(!memory.validate_address(RAM_START_ADDRESS + 1984));
    }

    /// LLD emits `.shstrtab` before `.strtab`. Symbol names must still be
    /// resolved through the symbol table's own `sh_link`, not through the
    /// first `SHT_STRTAB` section.
    #[test]
    fn setup_program_resolves_symbols_through_symtab_sh_link_under_lld_order() {
        let emulator = emulator_with(&tohost_program(5), &tohost_symbols(), StrtabOrder::Lld);
        assert_eq!(emulator.tohost_addr, TOHOST_ADDR);
        assert_eq!(
            emulator.get_address_of_symbol(&"_start".to_string()),
            Some(0x8000_0000)
        );
    }

    fn run(text: &[u32], gp: i64) -> (u64, u64) {
        let mut emulator = emulator_with(text, &tohost_symbols(), StrtabOrder::GnuLd);
        emulator.get_mut_cpu().x[3] = gp;
        let endcode = emulator.run_test(false, false);
        let tohost = emulator
            .get_mut_cpu()
            .get_mut_mmu()
            .load_doubleword_raw(TOHOST_ADDR);
        (endcode, tohost)
    }

    #[test]
    fn run_test_returns_the_htif_exit_code() {
        assert_eq!(run(&tohost_program(1), 0), (0, 1));
        assert_eq!(run(&tohost_program(3), 0), (1, 3));
        assert_eq!(run(&tohost_program(5), 0), (2, 5));
    }

    #[test]
    fn run_test_reports_a_spin_without_a_tohost_write_as_success() {
        assert_eq!(run(&[0x0000_006f], 0), (0, 0)); // jal x0, 0
    }

    #[test]
    fn run_test_reports_halts() {
        assert_eq!(run(&[JOLT_SUCCESS_WORD], 0), (0, 0));
        assert_eq!(run(&[0x0010_0073], 0), (1, 0)); // ebreak
    }

    /// An ELF without `tohost` is a Jolt guest: a spin is not a valid end.
    #[test]
    fn run_test_fails_a_stall_in_an_elf_without_tohost() {
        let symbols = tohost_symbols();
        let without_tohost = &symbols[..1];
        let mut emulator = Emulator::new(Box::new(DefaultTerminal::default()));
        emulator.get_mut_cpu().get_mut_mmu().jolt_device = Some(JoltDevice::new(&MemoryConfig {
            program_size: Some(4),
            ..Default::default()
        }));
        emulator.setup_program(&build_elf64(
            &[0x0000_006f], // j .
            without_tohost,
            StrtabOrder::GnuLd,
        ));
        assert_eq!(emulator.tohost_addr, 0);
        assert_eq!(emulator.run_test(false, false), 1);
    }

    /// Encoding `(gp << 1) | 1` with gp = 0x1cadd5ae9e2ac9c5 sets the HTIF
    /// device byte; with gp = 2^47 it sets command 1 with payload 1. Neither
    /// is an exit command, and a subsequent spin must fail.
    #[test]
    fn run_test_fails_a_spin_after_a_tohost_write_that_is_not_an_exit_command() {
        let halt_with_wide_code = [
            0x0011_9293, // slli x5, x3, 1
            0x0012_e293, // ori  x5, x5, 1
            0x8000_3337, // lui  x6, 0x80003
            0x0203_1313, // slli x6, x6, 32
            0x0203_5313, // srli x6, x6, 32
            0x0053_3023, // sd   x5, 0(x6)
            0x0000_006f, // jal  x0, 0
        ];
        assert_eq!(
            run(&halt_with_wide_code, 0x1cad_d5ae_9e2a_c9c5),
            (1, 0x395b_ab5d_3c55_938b)
        );
        assert_eq!(
            run(&halt_with_wide_code, 1 << 47),
            (1, 0x0001_0000_0000_0001)
        );
    }

    /// The interpreter must start from the RAM image preprocessing commits to,
    /// which holds every section in RAM, whatever its type.
    #[test]
    fn setup_program_loads_the_preprocessed_image_including_notes() {
        const NOTE_ADDR: u64 = 0x8000_1000;
        const NOTE: u64 = 0x1122_3344_5566_7788;
        let mut elf = build_elf64(&[JOLT_SUCCESS_WORD], &[], StrtabOrder::GnuLd);
        // The section header table ends the file, so append a sixth header and
        // then the contents it describes.
        let note_offset = elf.len() as u64 + 64;
        elf.extend(0u32.to_le_bytes()); // sh_name
        elf.extend(7u32.to_le_bytes()); // sh_type = SHT_NOTE
        for field in [0x2, NOTE_ADDR, note_offset, 8, 0, 8, 0] {
            // sh_flags = ALLOC, sh_addr, sh_offset, sh_size, sh_link and
            // sh_info, sh_addralign, sh_entsize
            elf.extend(u64::to_le_bytes(field));
        }
        elf.extend(NOTE.to_le_bytes());
        elf[0x3c..0x3e].copy_from_slice(&6u16.to_le_bytes()); // e_shnum

        let image = jolt_program::image::decode_elf(&elf, GUEST_PROFILE).unwrap();
        let mut emulator = Emulator::new(Box::new(DefaultTerminal::default()));
        let mmu = emulator.get_mut_cpu().get_mut_mmu();
        mmu.jolt_device = Some(JoltDevice::new(&MemoryConfig {
            program_size: Some(image.program_end - RAM_START_ADDRESS),
            ..Default::default()
        }));
        emulator.setup_program(&elf);

        let mmu = emulator.get_mut_cpu().get_mut_mmu();
        assert_eq!(mmu.load_doubleword_raw(NOTE_ADDR), NOTE);
        for (address, byte) in image.memory_init {
            assert_eq!(mmu.load_raw(address), byte, "{address:#x}");
        }
    }

    #[test]
    #[should_panic(expected = "does not seem ELF")]
    fn setup_program_rejects_non_elf_content() {
        let mut emulator = Emulator::new(Box::new(DefaultTerminal::default()));
        emulator.setup_program(b"definitely not an elf");
    }
}
