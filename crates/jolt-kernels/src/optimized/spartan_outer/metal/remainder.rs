//! Collapse only the Outer stream bit, then reuse the resident pair owner.
use super::super::b_folds::PreparedBFolds;
use super::super::guards::GuardInputs;
use super::*;
use crate::optimized::spartan_product::metal::{sum_partials, SplitWeights};
use bytemuck_derive::NoUninit;
use jolt_claims::protocols::jolt::JoltVirtualPolynomial;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoldParams {
    rows: OuterParams,
    first_terms: u32,
    second_terms: u32,
    d_bit: u32,
    c_bit: u32,
}
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct OuterTails {
    a0: F,
    a1: F,
    b0: F,
    b1: F,
}
const _: () = assert!(size_of::<OuterTails>() == 64 && size_of::<FoldParams>() == 48);
impl OuterTails {
    fn bound(&self, challenge: F) -> [F; 2] {
        [
            self.a0 + challenge * (self.a1 - self.a0),
            self.b0 + challenge * (self.b1 - self.b0),
        ]
    }
    fn add_mass(&self, sums: &mut [F; 3], mass: F, need_one: bool) {
        sums[0] += mass * self.a0 * self.b0;
        sums[1] += mass * (self.a1 - self.a0) * (self.b1 - self.b0);
        if need_one {
            sums[2] += mass * self.a1 * self.b1;
        }
    }
}

pub(super) struct FoldCoefficients {
    pub(super) columns: Vec<u32>,
    pub(super) weights: Vec<F>,
    pub(super) first_terms: u32,
    pub(super) second_terms: u32,
    pub(super) d_bit: u32,
    pub(super) c_bit: u32,
}
impl FoldCoefficients {
    pub(super) fn new(folds: &PreparedBFolds<F>) -> Result<Self, MetalError> {
        let descriptor = folds.descriptor();
        let canonical = spartan_outer_opening_columns();
        let columns = descriptor
            .first_columns
            .iter()
            .chain(descriptor.second_word_columns)
            .chain(descriptor.second_wide_columns)
            .map(|column| {
                canonical
                    .iter()
                    .position(|value| value == column)
                    .and_then(|index| native::column(SPARTAN_OUTER_R1CS_INPUTS[index]))
                    .ok_or_else(|| invalid("unsupported native B column"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let weights = descriptor
            .first_weights
            .iter()
            .chain(descriptor.second_word_weights)
            .chain(descriptor.second_wide_weights)
            .chain(descriptor.first_constant)
            .chain(descriptor.second_constant)
            .copied()
            .collect();
        let bit = |flag| {
            native::column(JoltVirtualPolynomial::OpFlags(flag))
                .and_then(|slot| slot.checked_sub(32))
                .ok_or_else(|| invalid("missing B constant flag"))
        };
        Ok(Self {
            columns,
            weights,
            first_terms: word(descriptor.first_weights.len())?,
            second_terms: word(
                descriptor.second_word_weights.len() + descriptor.second_wide_weights.len(),
            )?,
            d_bit: bit(CircuitFlags::DoNotUpdateUnexpandedPC)?,
            c_bit: bit(CircuitFlags::IsCompressed)?,
        })
    }
}

impl ResidentOuter {
    pub(super) fn prepare_remainder(
        &self,
        folds: &PreparedBFolds<F>,
        lagrange: &[F],
        eq: &GruenSplitEqPolynomial<F>,
    ) -> Result<Box<dyn PrefixProductDevice<F>>, MetalError> {
        let span = tracing::info_span!(
            "metal_outer_prepare",
            prefix = self.prefix,
            gpu_s = tracing::field::Empty
        );
        let _span = span.enter();
        let coefficients = FoldCoefficients::new(folds)?;
        let columns = DeviceBuffer::from_slice(&self.gpu.device, &coefficients.columns)?;
        let weights = DeviceBuffer::from_slice(&self.gpu.device, &coefficients.weights)?;
        let guard_values: Vec<_> = (0..1 << 15)
            .flat_map(|category| {
                let (first, second) = GuardInputs::from_category(category).values();
                [
                    fold_guards(lagrange, &first),
                    fold_guards(lagrange, &second),
                ]
            })
            .collect();
        let guards = DeviceBuffer::from_slice(&self.gpu.device, &guard_values)?;
        drop(guard_values);
        let core = self
            .source
            .shared
            .core
            .lock()
            .map_err(|_| invalid("Outer core poisoned"))?;
        let lookup = self
            .source
            .shared
            .lookup
            .lock()
            .map_err(|_| invalid("Outer lookup poisoned"))?;
        let extra = self
            .source
            .extra
            .lock()
            .map_err(|_| invalid("Outer extra poisoned"))?;
        let extra = extra
            .as_ref()
            .ok_or_else(|| invalid("Outer source released before prepare"))?;
        let mut category_owner = self
            .source
            .categories
            .lock()
            .map_err(|_| invalid("Outer categories poisoned"))?;
        let categories = category_owner
            .as_ref()
            .ok_or_else(|| invalid("Outer categories already consumed"))?;
        let values = DeviceBuffer::<MaybeUninit<F>>::uninit_in(
            &self.gpu.device,
            self.prefix * 2,
            self.heap.as_ref(),
        )?;
        let equality = SplitWeights::new(&self.gpu.device, eq.e_in_current(), eq.e_out_current())?;
        let blocks = self.prefix.div_ceil(equality.inner_len);
        if blocks > equality.outer_len {
            return Err(invalid("Outer prepare equality extent"));
        }
        let partials = DeviceBuffer::<MaybeUninit<F>>::uninit(&self.gpu.device, blocks * 3)?;
        let need_one = eq
            .round()
            .is_some_and(|round| round.linear_evals().1.is_zero())
            && !eq.current_scalar().is_zero();
        let params = FoldParams {
            rows: OuterParams {
                first_block: 0,
                blocks: word(blocks)?,
                count: word(self.prefix)?,
                in_len: word(equality.inner_len)?,
                prefix: word(self.prefix)?,
                cycles: word(core.cycles)?,
                columns: 0,
                need_one: u32::from(need_one),
            },
            first_terms: coefficients.first_terms,
            second_terms: coefficients.second_terms,
            d_bit: coefficients.d_bit,
            c_bit: coefficients.c_bit,
        };
        let mut batch = Batch::new(&self.gpu.device)?;
        // SAFETY: the native prefix and one category per row cover every read.
        // Each explicit row writes its two B values; each group writes three partials.
        unsafe {
            batch.dispatch_unchecked(
                self.gpu.library.pipeline(&host_name::<F>(PREPARE))?,
                &[
                    Binding::buffer(&core.buffer),
                    Binding::buffer(&*lookup),
                    Binding::buffer(extra),
                    Binding::buffer(&columns),
                    Binding::buffer(&weights),
                    Binding::buffer(categories),
                    Binding::buffer(&guards),
                    Binding::buffer(&equality.inner),
                    Binding::buffer(&equality.outer),
                    Binding::buffer(&values),
                    Binding::buffer(&partials),
                    Binding::value(&params),
                    Binding::value(&self.gpu.terms),
                ],
                Grid::linear(blocks * THREADS, THREADS),
            )?;
        }
        let gpu_s = batch.commit_and_wait()?.as_secs_f64();
        let _ = span.record("gpu_s", gpu_s);
        // SAFETY: completed groups wrote every partial and both B values for every explicit row.
        let (values, mut partials) = unsafe { (values.assume_init()?, partials.assume_init()?) };
        let mut pending: [F; 3] = sum_partials(&mut partials, 3)?
            .try_into()
            .map_err(|_| invalid("Outer partial width"))?;
        let (a, b) = if self.prefix < core.cycles {
            self.source.tail.folded_groups(lagrange)
        } else {
            ([F::zero(); 2], [F::zero(); 2])
        };
        let tails = OuterTails {
            a0: a[0],
            a1: a[1],
            b0: b[0],
            b1: b[1],
        };
        tails.add_mass(&mut pending, eq.suffix_weight(self.prefix), need_one);
        let categories = category_owner
            .take()
            .ok_or_else(|| invalid("Outer categories disappeared"))?;
        Ok(Box::new(DeviceOuter::Stream(Box::new(StreamColumns {
            heap: self.heap.clone(),
            gpu: Arc::clone(&self.gpu),
            values,
            categories,
            guards,
            prefix: self.prefix,
            tails,
            progress: StreamProgress::Message(pending),
        }))))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum StreamProgress {
    Message([F; 3]),
    Ready,
    Bind(F),
}
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct StreamColumns {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    heap: Option<Arc<BufferHeap>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gpu: Arc<OuterGpu>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    values: DeviceBuffer<F>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    categories: DeviceBuffer<u16>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    guards: DeviceBuffer<F>,
    prefix: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    tails: OuterTails,
    progress: StreamProgress,
}
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum DeviceOuter {
    Stream(Box<StreamColumns>),
    Bound(ResidentPair),
}
impl PrefixProductDevice<F> for DeviceOuter {
    fn bind(&mut self, challenge: F) -> Result<Option<[PrefixColumn<F>; 2]>, SumcheckError<F>> {
        match self {
            Self::Bound(pair) => pair.bind(challenge),
            Self::Stream(stream) => {
                if !matches!(stream.progress, StreamProgress::Ready) {
                    return Err(compute_error(invalid(
                        "Outer stream bind before message consumption",
                    )));
                }
                // The canonical kernel advances equality once after this call.
                // Its next products call supplies those exact new weights for
                // the fused stream bind/message, without a copied schedule.
                stream.progress = StreamProgress::Bind(challenge);
                Ok(None)
            }
        }
    }
    fn products(&mut self, eq: &GruenSplitEqPolynomial<F>) -> Result<[F; 3], SumcheckError<F>> {
        let (pair, result) = match self {
            Self::Bound(pair) => return pair.products(eq),
            Self::Stream(stream) => {
                match std::mem::replace(&mut stream.progress, StreamProgress::Ready) {
                    StreamProgress::Message(values) => return Ok(values),
                    StreamProgress::Bind(challenge) => {
                        stream.collapse(challenge, eq).map_err(compute_error)?
                    }
                    StreamProgress::Ready => {
                        return Err(compute_error(invalid(
                            "Outer stream message requested twice",
                        )))
                    }
                }
            }
        };
        *self = Self::Bound(pair);
        Ok(result)
    }
}
impl StreamColumns {
    fn collapse(
        &self,
        challenge: F,
        eq: &GruenSplitEqPolynomial<F>,
    ) -> Result<(ResidentPair, [F; 3]), MetalError> {
        let span = tracing::info_span!(
            "metal_outer_stream_bind",
            prefix = self.prefix,
            gpu_s = tracing::field::Empty
        );
        let _span = span.enter();
        let equality = SplitWeights::new(&self.gpu.device, eq.e_in_current(), eq.e_out_current())?;
        let pairs = self.prefix.div_ceil(2);
        let groups = pairs.div_ceil(equality.inner_len);
        if groups > equality.outer_len {
            return Err(invalid("Outer collapsed equality extent"));
        }
        let values = DeviceBuffer::<MaybeUninit<F>>::uninit_in(
            &self.gpu.device,
            self.prefix * 2,
            self.heap.as_ref(),
        )?;
        let partials = DeviceBuffer::<MaybeUninit<F>>::uninit(&self.gpu.device, groups * 3)?;
        let need_one = eq
            .round()
            .is_some_and(|round| round.linear_evals().1.is_zero())
            && !eq.current_scalar().is_zero();
        let params = OuterParams {
            first_block: 0,
            blocks: word(groups)?,
            count: word(self.prefix)?,
            in_len: word(equality.inner_len)?,
            prefix: word(self.prefix)?,
            cycles: 0,
            columns: 0,
            need_one: u32::from(need_one),
        };
        let mut batch = Batch::new(&self.gpu.device)?;
        // SAFETY: each pair writes its existing one/two bound rows, guarding
        // an odd missing row with the periodic tail; all partial groups write.
        unsafe {
            batch.dispatch_unchecked(
                self.gpu.library.pipeline(&host_name::<F>(COLLAPSE))?,
                &[
                    Binding::buffer(&self.values),
                    Binding::buffer(&self.categories),
                    Binding::buffer(&self.guards),
                    Binding::buffer(&equality.inner),
                    Binding::buffer(&equality.outer),
                    Binding::buffer(&values),
                    Binding::buffer(&partials),
                    Binding::value(&params),
                    Binding::value(&self.tails),
                    Binding::value(&challenge),
                ],
                Grid::linear(groups * THREADS, THREADS),
            )?;
        }
        let gpu_s = batch.commit_and_wait()?.as_secs_f64();
        let _ = span.record("gpu_s", gpu_s);
        // SAFETY: completed collapse wrote both fields in every logical output row and all partials.
        let (values, mut partials) = unsafe { (values.assume_init()?, partials.assume_init()?) };
        let mut result: [F; 3] = sum_partials(&mut partials, 3)?
            .try_into()
            .map_err(|_| invalid("Outer collapse partial width"))?;
        let tails = self.tails.bound(challenge);
        let mass = eq.suffix_weight(pairs) * tails[0] * tails[1];
        result[0] += mass;
        if need_one {
            result[2] += mass;
        }
        // This message is returned now; the shared pair starts without a
        // pending copy and retains only already-bound columns and their tail.
        let pair = ResidentPair::from_bound(
            Arc::clone(&self.gpu.pairs),
            values,
            self.prefix,
            tails,
            self.heap.clone(),
        );
        Ok((pair, result))
    }
}
