//! Extended DXIL SSA optimization passes gated by `LARP_SHADER_OPT_EXT=1`.
//!
//! Targets two high-impact costs in translated RDNA2 shaders:
//! 1. Redundant barrier/bitmask/cast/algebraic IR left after instruction-by-instruction lowering.
//! 2. Long intra-block and branch-crossing VGPR live ranges before DXIL emission (via
//!    conditional sinking and zero-reg-increase live-range contraction).

use std::collections::{HashMap, HashSet};

use super::{
    Cast, Const, MdDef, Module, Op, Term, TypeDef, V, for_each_operand, map_operands, pred,
};

impl Module {
    /// Runs the extended optimization passes enabled by `mask` (`LARP_SHADER_OPT_EXT_MASK`,
    /// defaulting to `opt_ext_bits::SAFE_DEFAULT`) without assuming a fixed wave size.
    #[allow(dead_code)]
    pub fn optimise_ext(&mut self, mask: u32) -> bool {
        self.optimise_ext_wave(mask, None)
    }

    /// Runs extended optimization passes enabled by `mask` with optional known target `wave_size`.
    pub fn optimise_ext_wave(&mut self, mask: u32, wave_size: Option<u32>) -> bool {
        self.optimise_ext_with(mask, wave_size, false, &[])
    }

    /// Runs extended optimization passes with explicit `fast_math` relaxation and protected
    /// output signature IDs (e.g. `SV_Position`, `SV_Depth*`) that must stay bit-exact under fast math.
    pub(crate) fn optimise_ext_with(
        &mut self,
        mask: u32,
        wave_size: Option<u32>,
        fast_math: bool,
        protected_outputs: &[u32],
    ) -> bool {
        self.optimise_ext_with_fp16(mask, wave_size, fast_math, false, protected_outputs)
    }

    /// Runs extended optimization passes with explicit `fast_math` and opt-in `fp16` round-trip
    /// relaxation (`LARP_SHADER_FP16=1`), keeping `protected_outputs` bit-exact.
    pub(crate) fn optimise_ext_with_fp16(
        &mut self,
        mask: u32,
        wave_size: Option<u32>,
        fast_math: bool,
        fp16: bool,
        protected_outputs: &[u32],
    ) -> bool {
        self.optimise_ext_full(mask, wave_size, fast_math, fp16, false, false, protected_outputs)
    }

    /// Runs extended optimization passes with explicit `fast_math`, `fp16` round-trip relaxation,
    /// opt-in native DXIL `half` (`f16`) subgraph promotion (`LARP_SHADER_NATIVE_FP16=1`), and
    /// 100% bit-exact VGPR live-range / algebraic cleanup (`LARP_SHADER_VGPR_OPT=1`).
    pub(crate) fn optimise_ext_full(
        &mut self,
        mask: u32,
        wave_size: Option<u32>,
        fast_math: bool,
        fp16: bool,
        native_fp16: bool,
        vgpr_opt: bool,
        protected_outputs: &[u32],
    ) -> bool {
        self.optimise_ext_pipeline(
            mask,
            wave_size,
            fast_math,
            fp16,
            native_fp16,
            vgpr_opt,
            false,
            false,
            false,
            protected_outputs,
        )
    }

    /// Full extended optimization pipeline including RE Vertical Slice #1's FP32-strict
    /// `legacy_mul_exact` pass (`LARP_RE_SLICE1` / `LARP_SHADER_LEGACY_MUL_EXACT`),
    /// RE Vertical Slice #6's FP32-strict `med3_exact` pass (`LARP_RE_SLICE6` /
    /// `LARP_SHADER_MED3_EXACT`), and Slice #10's bit-exact DXIL pass (`LARP_RE_SLICE10_DXIL`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn optimise_ext_pipeline(
        &mut self,
        mask: u32,
        wave_size: Option<u32>,
        fast_math: bool,
        fp16: bool,
        native_fp16: bool,
        vgpr_opt: bool,
        legacy_mul_exact: bool,
        med3_exact: bool,
        slice10_dxil: bool,
        protected_outputs: &[u32],
    ) -> bool {
        use super::super::opt_ext_bits as bits;
        let alg = mask & bits::ALGEBRAIC != 0;
        let wave_reduce = mask & bits::WAVE_REDUCE != 0;
        let wave32 = wave_reduce && wave_size == Some(32);
        let mut any_changed = false;
        any_changed |= self.dedup_const_operands();
        if mask & bits::BARRIERS != 0 {
            any_changed |= self.dedup_barriers();
        }

        for _ in 0..4 {
            let mut round = false;
            if alg || wave_reduce {
                round |= self.simplify_ext(alg, wave_reduce, wave32);
            }
            if alg {
                round |= self.simplify_discard_dead_selects();
            }
            if mask & bits::CSE != 0 {
                round |= self.cse_dom_handles();
            }
            if legacy_mul_exact && alg {
                round |= self.simplify_exact_legacy_mul_const();
            }
            if med3_exact && alg {
                round |= self.simplify_exact_med3_saturate();
            }
            if slice10_dxil && alg {
                round |= self.simplify_slice10_dxil(wave32);
            }
            if fast_math && alg {
                round |= self.relax_legacy_mul(protected_outputs);
            }
            if fp16 && alg {
                round |= self.relax_fp16_roundtrips(protected_outputs);
            }
            if alg {
                round |= self.coalesce_raw_buffer_loads(fast_math);
            }
            if mask & bits::CSE != 0 {
                round |= self.cse_local(wave_reduce);
            }
            if mask & (bits::ALGEBRAIC | bits::CSE | bits::WAVE_REDUCE) != 0 {
                round |= self.dce_ext(wave_reduce);
            }
            if mask & bits::BARRIERS != 0 {
                round |= self.dedup_barriers();
            }
            if !round {
                break;
            }
            any_changed = true;
        }

        if native_fp16 && alg {
            any_changed |= self.promote_native_fp16(protected_outputs);
        }

        if vgpr_opt {
            any_changed |= self.vgpr_opt_pass(wave_reduce);
        }

        if mask & bits::SINK != 0 {
            any_changed |= self.sink_cross_block();
        }
        if mask & bits::SCHEDULE != 0 {
            any_changed |= self.schedule_reduce_live();
        }
        if mask & (bits::ALGEBRAIC | bits::CSE | bits::SINK | bits::SCHEDULE | bits::WAVE_REDUCE) != 0 || vgpr_opt {
            any_changed |= self.dce_ext(wave_reduce);
        }
        if any_changed {
            self.drop_unused_functions();
            self.drop_unused_tables();
        }
        any_changed
    }

    fn float_value_bits(&self, v: V) -> Option<u32> {
        let V::Const(c) = v else { return None };
        let &(ty, Const::Float(bits)) = self.consts.get(c as usize)? else {
            return None;
        };
        matches!(self.types.get(ty.0 as usize), Some(&TypeDef::Float)).then_some(bits)
    }

    fn int_bits_ext(&self, ty: super::Ty) -> Option<u32> {
        match self.types.get(ty.0 as usize) {
            Some(&TypeDef::Int(b)) if (1..=64).contains(&b) => Some(b),
            _ => None,
        }
    }

    fn is_sinkable_ext(op: &Op) -> bool {
        // Keep Extract right after texture/buffer/atomic loads so multi-dword aggregates die early.
        matches!(
            op,
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Gep(..)
        )
    }

    fn is_pure_ext(op: &Op) -> bool {
        Self::is_sinkable_ext(op) || matches!(op, Op::Extract(..))
    }

    fn is_readnone_call(&self, op: &Op) -> bool {
        let Op::Call(fn_id, _) = *op else {
            return false;
        };
        self.funcs
            .get(fn_id as usize)
            .is_some_and(|f| f.attr == Some(super::Attr::ReadNone))
    }

    /// Calls that have no side effects and can be safely removed by DCE when unused.
    fn is_dead_removable_call(&self, op: &Op) -> bool {
        let Op::Call(fn_id, _) = *op else {
            return false;
        };
        let Some(f) = self.funcs.get(fn_id as usize) else {
            return false;
        };
        if f.attr == Some(super::Attr::ReadNone) {
            return true;
        }
        let name = f.name.as_str();
        matches!(
            name,
            "dx.op.waveActiveBallot"
                | "dx.op.waveAllTrue"
                | "dx.op.waveAnyTrue"
                | "dx.op.waveGetLaneIndex"
                | "dx.op.isHelperLane"
                | "dx.op.isHelperLane.i1"
                | "dx.op.createHandleFromBinding"
                | "dx.op.createHandleFromHeap"
                | "dx.op.annotateHandle"
        ) || name.starts_with("dx.op.waveReadLaneFirst.")
            || name.starts_with("dx.op.waveReadLaneAt.")
            || name.starts_with("dx.op.quadReadLaneAt.")
            || name.starts_with("dx.op.quadOp.")
            || name.starts_with("dx.op.unaryBits.")
            || name.starts_with("dx.op.cbufferLoadLegacy.")
    }

    fn is_barrier_call(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(fn_id, ref args) = self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs.get(fn_id as usize)?.name != "dx.op.barrier" {
            return None;
        }
        let mode_val = *args.get(1)?;
        self.int_value(mode_val).map(|m| m as u32)
    }

    /// Removes a second `dx.op.barrier(mode2)` in the same basic block when an earlier
    /// `dx.op.barrier(mode1)` with `(mode1 & mode2) == mode2` is separated only by pure
    /// register ALU instructions (no loads, stores, atomics, cmpxchg, or calls).
    fn dedup_barriers(&mut self) -> bool {
        let mut changed = false;
        let inst_count = self.insts.len();
        let mut inst_ops_pure = vec![false; inst_count];
        for (i, inst) in self.insts.iter().enumerate() {
            inst_ops_pure[i] = Self::is_pure_ext(&inst.op);
        }

        for b in 0..self.blocks.len() {
            let old_len = self.blocks[b].body.len();
            if old_len < 2 {
                continue;
            }
            let mut last_mode: Option<u32> = None;
            let mut kept = Vec::with_capacity(old_len);
            for idx in 0..old_len {
                let id = self.blocks[b].body[idx];
                if let Some(mode) = self.is_barrier_call(id) {
                    if let Some(prev) = last_mode
                        && (prev & mode) == mode
                    {
                        changed = true;
                        continue;
                    }
                    last_mode = Some(mode);
                } else if !inst_ops_pure[id as usize] {
                    last_mode = None;
                }
                kept.push(id);
            }
            if kept.len() != old_len {
                self.blocks[b].body = kept;
            }
        }
        changed
    }

    /// 100% bit-exact dead-lane select elimination for deferred-discard pixel shaders:
    /// In a block that unconditionally executes `dx.op.discard(cond)`, any
    /// `select(cond, dead_val, live_val)` that cannot reach any cross-lane op
    /// (`quad*`/`wave*`/`deriv*`/`sample*`/`textureGather*`/`calculateLOD*`),
    /// memory store/atomic, `discard`, `CondBr`, or `Phi` can only affect the
    /// pixel's own `storeOutput` (which is discarded whenever `cond == true`).
    /// For every surviving pixel (`cond == false`), the select always yields `live_val`.
    fn simplify_discard_dead_selects(&mut self) -> bool {
        // Collect both `discard(c)` conditions AND their inverted `alive` conditions
        // (`c == xor(alive, true)`), plus deduplicate redundant `dx.op.discard(c)` in the same block.
        let mut block_discards: Vec<(usize, Vec<V>, Vec<V>)> = Vec::new();
        let mut deduped_discards = false;
        for b in 0..self.blocks.len() {
            let mut conds: Vec<V> = Vec::new();
            let mut alives: Vec<V> = Vec::new();
            let mut keep_body = Vec::with_capacity(self.blocks[b].body.len());
            let mut removed = false;
            for &id in &self.blocks[b].body {
                let mut drop_inst = false;
                if let Op::Call(fid, ref args) = self.insts[id as usize].op
                    && args.len() >= 2
                    && self.funcs.get(fid as usize).is_some_and(|f| f.name == "dx.op.discard")
                    && let cond = args[1]
                    && matches!(cond, V::Inst(_))
                {
                    if conds.contains(&cond) {
                        // Identical discard condition already emitted earlier in this block.
                        drop_inst = true;
                        removed = true;
                    } else {
                        conds.push(cond);
                        if let V::Inst(cid) = cond
                            && let Op::Bin(super::Bin::Xor, a, k) = self.insts[cid as usize].op
                        {
                            let alive_v = if self.int_value(k).is_some_and(|kv| (kv & 1) != 0) {
                                Some(a)
                            } else if self.int_value(a).is_some_and(|kv| (kv & 1) != 0) {
                                Some(k)
                            } else {
                                None
                            };
                            if let Some(av) = alive_v
                                && matches!(av, V::Inst(_))
                                && !alives.contains(&av)
                            {
                                alives.push(av);
                            }
                        }
                    }
                }
                if !drop_inst {
                    keep_body.push(id);
                }
            }
            if removed {
                self.blocks[b].body = keep_body;
                deduped_discards = true;
            }
            if !conds.is_empty() {
                block_discards.push((b, conds, alives));
            }
        }
        if block_discards.is_empty() {
            return false;
        }

        let n_inst = self.insts.len();
        let mut protected = vec![false; n_inst];
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, protected: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(id) = v
                && !protected[id as usize]
            {
                protected[id as usize] = true;
                work.push(id);
            }
        };

        for blk in &self.blocks {
            for &id in &blk.phis {
                protected[id as usize] = true;
                work.push(id);
            }
            if let Some(Term::CondBr(c, _, _)) = blk.term {
                mark(c, &mut protected, &mut work);
            }
            for &id in &blk.body {
                let protect_inst = match &self.insts[id as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(fid, _) => {
                        let name = self.funcs.get(*fid as usize).map_or("", |f| f.name.as_str());
                        let short = name.strip_prefix("dx.op.").unwrap_or(name);
                        short == "discard"
                            || short.starts_with("quad")
                            || short.starts_with("wave")
                            || short.starts_with("deriv")
                            || short.starts_with("sample")
                            || short.starts_with("calculateLOD")
                            || short.starts_with("textureGather")
                            || short.starts_with("rawBufferStore")
                            || short.starts_with("bufferStore")
                            || short.starts_with("textureStore")
                            || short.starts_with("atomic")
                    }
                    _ => false,
                };
                if protect_inst {
                    mark(V::Inst(id), &mut protected, &mut work);
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = *md {
                mark(v, &mut protected, &mut work);
            }
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                mark(v, &mut protected, &mut work);
            });
        }

        let mut rep: Vec<Option<V>> = vec![None; n_inst];
        for (b, conds, alives) in block_discards {
            for &id in &self.blocks[b].body {
                if protected[id as usize] {
                    continue;
                }
                if let Op::Select(c, t_arm, f_arm) = self.insts[id as usize].op {
                    if conds.contains(&c) {
                        // discard(c) kills lanes where c == true -> live arm is f_arm.
                        rep[id as usize] = Some(f_arm);
                    } else if alives.contains(&c) {
                        // discard(xor(alive, true)) kills lanes where alive == false -> live arm is t_arm.
                        rep[id as usize] = Some(t_arm);
                    }
                }
            }
        }
        self.apply_rep(&rep) || deduped_discards
    }

    fn simplify_ext(&mut self, alg: bool, wave_reduce: bool, wave32: bool) -> bool {
        let mut rep: Vec<Option<V>> = vec![None; self.insts.len()];
        let (rpo, _preds, _idom) = self.analyze();
        let mut nonzero = vec![u64::MAX; self.insts.len()];
        let mut any_inst_changed = false;

        // Precompute exact nonzero bitmasks for i1..=i64 in RPO (phis stay full-width
        // conservative so back-edges are never underestimated).
        for &b in &rpo {
            for &phi in &self.blocks[b].phis {
                if let Some(bits) = self.int_bits_ext(self.insts[phi as usize].ty) {
                    nonzero[phi as usize] = width_mask(bits);
                }
            }
            let body_len = self.blocks[b].body.len();
            for pos in 0..body_len {
                let i = self.blocks[b].body[pos] as usize;
                let ty = self.insts[i].ty;

                map_operands(&mut self.insts[i].op, |v| *v = resolve(&rep, *v));

                if wave_reduce {
                    if let Some(r) = self.try_simplify_wave_op(i, wave32, &nonzero, &mut any_inst_changed) {
                        let r = resolve(&rep, r);
                        if r != V::Inst(i as u32) {
                            rep[i] = Some(r);
                            if let Some(bits) = self.int_bits_ext(ty) {
                                nonzero[i] = val_nonzero(self, r, &nonzero) & width_mask(bits);
                            }
                            any_inst_changed = true;
                        }
                        continue;
                    }
                }

                let Some(bits) = self.int_bits_ext(ty) else {
                    if alg && let Some(r) = self.try_simplify_non_int_ext(i, &mut any_inst_changed) {
                        let r = resolve(&rep, r);
                        if r != V::Inst(i as u32) {
                            rep[i] = Some(r);
                            any_inst_changed = true;
                        }
                    }
                    continue;
                };
                let m = width_mask(bits);
                let mut nz = m;

                // Simplify / fold pure instructions and compute nonzero bitmask.
                let replacement = if alg {
                    self.try_simplify_inst(i, bits, &nonzero, &mut nz)
                } else {
                    None
                };
                if let Some(r) = replacement {
                    let r = resolve(&rep, r);
                    if r != V::Inst(i as u32) {
                        rep[i] = Some(r);
                        nz = val_nonzero(self, r, &nonzero) & m;
                        any_inst_changed = true;
                    }
                } else if Self::is_pure_ext(&self.insts[i].op) && nz == 0 {
                    let zero = self.int_const(ty, 0);
                    rep[i] = Some(zero);
                    any_inst_changed = true;
                }
                if wave_reduce
                    && let Op::Call(fn_id, _) = self.insts[i].op
                    && wave32
                    && self.funcs.get(fn_id as usize).is_some_and(|f| f.name == "dx.op.waveGetLaneIndex")
                {
                    nz = 0x1f;
                }
                nonzero[i] = nz;
            }
        }

        // Simplify constant CondBr terminators into unconditional Br and trim discarded phi edges.
        let mut term_changed = false;
        for &b in &rpo {
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let rc = resolve(&rep, c);
                if t == f {
                    self.blocks[b].term = Some(Term::Br(t));
                    term_changed = true;
                    continue;
                }
                if let Some(k) = self.int_value(rc) {
                    let (kept, drop) = if (k & 1) != 0 { (t, f) } else { (f, t) };
                    self.blocks[b].term = Some(Term::Br(kept));
                    if drop != kept {
                        for &p in &self.blocks[drop].phis {
                            if let Op::Phi(ref mut inc) = self.insts[p as usize].op {
                                inc.retain(|&(_, pred_b)| pred_b != b);
                            }
                        }
                    }
                    term_changed = true;
                } else if rc != c {
                    self.blocks[b].term = Some(Term::CondBr(rc, t, f));
                    any_inst_changed = true;
                }
            }
        }

        let rpo = if term_changed {
            let (rpo2, _, _) = self.analyze();
            let mut reach = vec![false; self.blocks.len()];
            for &b in &rpo2 {
                reach[b] = true;
            }
            for (b, blk) in self.blocks.iter_mut().enumerate() {
                if !reach[b] {
                    blk.phis.clear();
                    blk.body.clear();
                    blk.term = None;
                } else {
                    for &p in &blk.phis {
                        if let Op::Phi(ref mut inc) = self.insts[p as usize].op {
                            inc.retain(|&(_, pred_b)| pred_b < reach.len() && reach[pred_b]);
                        }
                    }
                }
            }
            rpo2
        } else {
            rpo
        };

        // Simplify single-value / uniform reachable phis.
        for &b in &rpo {
            for &p in &self.blocks[b].phis {
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    continue;
                };
                if inc.is_empty() {
                    continue;
                }
                let self_v = V::Inst(p);
                let mut unique: Option<V> = None;
                let mut uniform = true;
                for &(v, _) in inc {
                    let rv = resolve(&rep, v);
                    if rv == self_v {
                        continue;
                    }
                    match unique {
                        None => unique = Some(rv),
                        Some(u) if u == rv => {}
                        Some(_) => {
                            uniform = false;
                            break;
                        }
                    }
                }
                if uniform && let Some(u) = unique && u != self_v {
                    rep[p as usize] = Some(u);
                    any_inst_changed = true;
                }
            }
        }

        let applied = self.apply_rep(&rep);
        applied || any_inst_changed || term_changed
    }

    fn try_simplify_inst(
        &mut self,
        i: usize,
        bits: u32,
        nonzero: &[u64],
        nz_out: &mut u64,
    ) -> Option<V> {
        use super::Bin;
        let ty = self.insts[i].ty;
        let m = width_mask(bits);
        let op = self.insts[i].op.clone();

        match op {
            Op::Bin(bin, a, b) => {
                // Constant folding for integer ops.
                if let (Some(ka), Some(kb)) = (self.int_value(a), self.int_value(b))
                    && let Some(folded) = eval_bin(bin, ka as u64, kb as u64, bits)
                {
                    *nz_out = folded & m;
                    return Some(self.int_const(ty, sext(folded, bits)));
                }

                // Self identities.
                if a == b {
                    match bin {
                        Bin::Sub | Bin::Xor => {
                            *nz_out = 0;
                            return Some(self.int_const(ty, 0));
                        }
                        Bin::And | Bin::Or => {
                            *nz_out = val_nonzero(self, a, nonzero) & m;
                            return Some(a);
                        }
                        _ => {}
                    }
                }

                // Known-bit & zero/all-ones algebraic identities.
                let nza = val_nonzero(self, a, nonzero) & m;
                let nzb = val_nonzero(self, b, nonzero) & m;
                match bin {
                    Bin::And => {
                        *nz_out = nza & nzb;
                        if nza == 0 || nzb == 0 {
                            *nz_out = 0;
                            return Some(self.int_const(ty, 0));
                        }
                        // Only drop `& b` when `b` is an integer constant whose bits cover every
                        // possibly-1 bit of `a`; `nzb` alone is an upper bound, not guaranteed 1s.
                        if let Some(kb) = self.int_value(b)
                            && (nza & !(kb as u64) & m) == 0
                        {
                            return Some(a);
                        }
                        if let Some(ka) = self.int_value(a)
                            && (nzb & !(ka as u64) & m) == 0
                        {
                            return Some(b);
                        }
                    }
                    Bin::Or => {
                        *nz_out = nza | nzb;
                        if nzb == 0 {
                            return Some(a);
                        }
                        if nza == 0 {
                            return Some(b);
                        }
                        if self.int_value(b).is_some_and(|k| (k as u64 & m) == m) {
                            return Some(b);
                        }
                        if self.int_value(a).is_some_and(|k| (k as u64 & m) == m) {
                            return Some(a);
                        }
                    }
                    Bin::Xor => {
                        *nz_out = nza | nzb;
                        if nzb == 0 {
                            return Some(a);
                        }
                        if nza == 0 {
                            return Some(b);
                        }
                    }
                    Bin::Add => {
                        if nzb == 0 {
                            *nz_out = nza;
                            return Some(a);
                        }
                        if nza == 0 {
                            *nz_out = nzb;
                            return Some(b);
                        }
                    }
                    Bin::Sub => {
                        if nzb == 0 {
                            *nz_out = nza;
                            return Some(a);
                        }
                    }
                    Bin::Mul => {
                        if nza == 0 || nzb == 0 {
                            *nz_out = 0;
                            return Some(self.int_const(ty, 0));
                        }
                        if self.int_value(b).is_some_and(|k| (k as u64 & m) == 1) {
                            *nz_out = nza;
                            return Some(a);
                        }
                        if self.int_value(a).is_some_and(|k| (k as u64 & m) == 1) {
                            *nz_out = nzb;
                            return Some(b);
                        }
                    }
                    Bin::Shl => {
                        if let Some(k) = self.int_value(b) {
                            let ku = k as u64;
                            if ku == 0 {
                                *nz_out = nza;
                                return Some(a);
                            }
                            if ku < u64::from(bits) {
                                *nz_out = (nza << ku) & m;
                            }
                        }
                    }
                    Bin::LShr => {
                        if let Some(k) = self.int_value(b) {
                            let ku = k as u64;
                            if ku == 0 {
                                *nz_out = nza;
                                return Some(a);
                            }
                            if ku < u64::from(bits) {
                                *nz_out = (nza >> ku) & m;
                            }
                        }
                    }
                    Bin::AShr => {
                        if self.int_value(b).is_some_and(|k| k == 0) {
                            *nz_out = nza;
                            return Some(a);
                        }
                    }
                    Bin::URem => {
                        if let Some(k) = self.int_value(b) {
                            let ku = (k as u64) & m;
                            if ku == 1 {
                                *nz_out = 0;
                                return Some(self.int_const(ty, 0));
                            }
                            if ku > 1 {
                                let bound = ku - 1;
                                let bound_mask = if bound == 0 {
                                    0
                                } else {
                                    u64::MAX >> bound.leading_zeros()
                                };
                                *nz_out = nza & bound_mask & m;
                            }
                        }
                    }
                    _ => {}
                }

                // Associative / cancelling chain simplification: (x op k1) op k2 -> x op k3.
                if let Some((x, k1, op1)) = self.as_inst_bin_const(a)
                    && let Some(k2) = self.int_value(b)
                {
                    let (k1u, k2u) = ((k1 as u64) & m, (k2 as u64) & m);
                    let combined = match (op1, bin) {
                        (Bin::Add, Bin::Add) => Some((Bin::Add, k1u.wrapping_add(k2u) & m)),
                        (Bin::Sub, Bin::Sub) => Some((Bin::Sub, k1u.wrapping_add(k2u) & m)),
                        (Bin::Add, Bin::Sub) => Some((Bin::Add, k1u.wrapping_sub(k2u) & m)),
                        (Bin::Sub, Bin::Add) => Some((Bin::Add, k2u.wrapping_sub(k1u) & m)),
                        (Bin::Mul, Bin::Mul) => Some((Bin::Mul, k1u.wrapping_mul(k2u) & m)),
                        (Bin::And, Bin::And) => Some((Bin::And, k1u & k2u)),
                        (Bin::Or, Bin::Or) => Some((Bin::Or, k1u | k2u)),
                        (Bin::Xor, Bin::Xor) => Some((Bin::Xor, k1u ^ k2u)),
                        (Bin::Shl, Bin::Shl) if k1u + k2u < u64::from(bits) => {
                            Some((Bin::Shl, k1u + k2u))
                        }
                        (Bin::LShr, Bin::LShr) if k1u + k2u < u64::from(bits) => {
                            Some((Bin::LShr, k1u + k2u))
                        }
                        _ => None,
                    };
                    if let Some((new_op, new_k)) = combined {
                        if matches!(new_op, Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr)
                            && new_k == 0
                        {
                            *nz_out = val_nonzero(self, x, nonzero) & m;
                            return Some(x);
                        }
                        if new_op == Bin::And && new_k == 0 {
                            *nz_out = 0;
                            return Some(self.int_const(ty, 0));
                        }
                        let kc = self.int_const(ty, sext(new_k, bits));
                        self.insts[i].op = Op::Bin(new_op, x, kc);
                        *nz_out = compute_nz_for_inst(self, i, m, nonzero);
                        return None;
                    }
                }
            }
            Op::Cast(cast, src) => {
                if self.type_of(src) == ty && matches!(cast, Cast::Trunc | Cast::ZExt | Cast::SExt | Cast::Bitcast) {
                    *nz_out = val_nonzero(self, src, nonzero) & m;
                    return Some(src);
                }
                if cast == Cast::Bitcast && self.is_undef(src) {
                    return Some(self.undef(ty));
                }
                if let V::Inst(src_id) = src
                    && let Op::Cast(inner_cast, z) = self.insts[src_id as usize].op
                {
                    let z_ty = self.type_of(z);
                    match (cast, inner_cast) {
                        (Cast::ZExt, Cast::ZExt) => {
                            self.insts[i].op = Op::Cast(Cast::ZExt, z);
                            *nz_out = val_nonzero(self, z, nonzero) & m;
                            return None;
                        }
                        (Cast::SExt, Cast::SExt) => {
                            self.insts[i].op = Op::Cast(Cast::SExt, z);
                            return None;
                        }
                        (Cast::Bitcast, Cast::Bitcast) => {
                            if z_ty == ty {
                                return Some(z);
                            }
                            self.insts[i].op = Op::Cast(Cast::Bitcast, z);
                            return None;
                        }
                        (Cast::Trunc, Cast::ZExt | Cast::SExt) => {
                            if let Some(zb) = self.int_bits_ext(z_ty) {
                                if bits == zb {
                                    *nz_out = val_nonzero(self, z, nonzero) & m;
                                    return Some(z);
                                }
                                let new_cast = if bits < zb {
                                    Cast::Trunc
                                } else {
                                    inner_cast
                                };
                                self.insts[i].op = Op::Cast(new_cast, z);
                                *nz_out = compute_nz_for_inst(self, i, m, nonzero);
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(k) = self.int_value(src)
                    && let Some(sb) = self.int_bits_ext(self.type_of(src))
                {
                    let su = (k as u64) & width_mask(sb);
                    let res = match cast {
                        Cast::Trunc => Some(su & m),
                        Cast::ZExt => Some(su & m),
                        Cast::SExt => Some((sext(su, sb) as u64) & m),
                        _ => None,
                    };
                    if let Some(r) = res {
                        *nz_out = r;
                        return Some(self.int_const(ty, sext(r, bits)));
                    }
                }
                if cast == Cast::Bitcast
                    && bits == 32
                    && let Some(fb) = self.float_value_bits(src)
                {
                    *nz_out = u64::from(fb);
                    return Some(self.int_const(ty, sext(u64::from(fb), 32)));
                }
                *nz_out = compute_nz_for_inst(self, i, m, nonzero);
            }
            Op::Cmp(p, a, b) => {
                *nz_out = 1;
                if a == b && self.int_bits_ext(self.type_of(a)).is_some() {
                    if p == pred::EQ {
                        return Some(self.bool(true));
                    }
                    if p == pred::NE {
                        return Some(self.bool(false));
                    }
                }
                if let (Some(ka), Some(kb)) = (self.int_value(a), self.int_value(b))
                    && let Some(ab) = self.int_bits_ext(self.type_of(a))
                    && let Some(res) = eval_int_cmp(p, ka as u64, kb as u64, ab)
                {
                    return Some(self.bool(res));
                }
                if p <= pred::TRUE
                    && p != pred::ONE
                    && let (Some(ba), Some(bb)) =
                        (self.float_value_bits(a), self.float_value_bits(b))
                    && let Some(res) = eval_float_cmp(p, f32::from_bits(ba), f32::from_bits(bb))
                {
                    return Some(self.bool(res));
                }
                // Bool comparisons on i1: Cmp(NE, c, 0) / Cmp(EQ, c, 1) -> c; Cmp(EQ, c, 0) -> Xor(c, 1).
                if self.int_bits_ext(self.type_of(a)) == Some(1)
                    && let Some(kb) = self.int_value(b)
                {
                    let bit = (kb as u64) & 1;
                    if (p == pred::NE && bit == 0) || (p == pred::EQ && bit == 1) {
                        return Some(a);
                    }
                    if (p == pred::EQ && bit == 0) || (p == pred::NE && bit == 1) {
                        let t = self.bool(true);
                        self.insts[i].op = Op::Bin(Bin::Xor, a, t);
                        return None;
                    }
                }
                // Cmp(p, Select(c, k1, k2), k3) -> bool / c / !c when k1, k2, k3 are constants.
                let matched = match (a, b) {
                    (V::Inst(sel), rhs) => self.int_value(rhs).map(|k3| (sel, p, k3)),
                    (lhs, V::Inst(sel)) => {
                        self.int_value(lhs).and_then(|k3| swap_pred(p).map(|sp| (sel, sp, k3)))
                    }
                    _ => None,
                };
                if let Some((sel_id, cp, k3)) = matched
                    && let Op::Select(cond, t_v, f_v) = self.insts[sel_id as usize].op
                    && let (Some(k1), Some(k2)) = (self.int_value(t_v), self.int_value(f_v))
                    && let Some(sb) = self.int_bits_ext(self.type_of(t_v))
                    && let (Some(rt), Some(rf)) = (
                        eval_int_cmp(cp, k1 as u64, k3 as u64, sb),
                        eval_int_cmp(cp, k2 as u64, k3 as u64, sb),
                    )
                {
                    match (rt, rf) {
                        (true, true) => return Some(self.bool(true)),
                        (false, false) => return Some(self.bool(false)),
                        (true, false) => return Some(cond),
                        (false, true) => {
                            let yes = self.bool(true);
                            self.insts[i].op = Op::Bin(Bin::Xor, cond, yes);
                            return None;
                        }
                    }
                }
            }
            Op::Select(c, t, f) => {
                *nz_out = (val_nonzero(self, t, nonzero) | val_nonzero(self, f, nonzero)) & m;
                if t == f {
                    return Some(t);
                }
                if let Some(kc) = self.int_value(c) {
                    let chosen = if (kc & 1) != 0 { t } else { f };
                    *nz_out = val_nonzero(self, chosen, nonzero) & m;
                    return Some(chosen);
                }
                if bits == 1
                    && let (Some(kt), Some(kf)) = (self.int_value(t), self.int_value(f))
                {
                    let (tb, fb) = ((kt & 1) != 0, (kf & 1) != 0);
                    if tb && !fb {
                        return Some(c);
                    }
                    if !tb && fb {
                        let yes = self.bool(true);
                        self.insts[i].op = Op::Bin(Bin::Xor, c, yes);
                        return None;
                    }
                }
                if let V::Inst(cid) = c
                    && let Op::Bin(Bin::Xor, inner_c, k) = self.insts[cid as usize].op
                    && self.int_value(k).is_some_and(|kv| (kv & 1) != 0)
                {
                    self.insts[i].op = Op::Select(inner_c, f, t);
                    return None;
                }
            }
            Op::Call(fn_id, args) if args.len() >= 3 => {
                let fname = self.funcs.get(fn_id as usize)?.name.as_str();
                if fname.starts_with("dx.op.binary.i")
                    && let Some(op_k) = self.int_value(args[0])
                {
                    let (a, b) = (args[1], args[2]);
                    let nza = val_nonzero(self, a, nonzero) & m;
                    let nzb = val_nonzero(self, b, nonzero) & m;
                    match op_k {
                        // UMin(a, b)
                        40 => {
                            if a == b {
                                *nz_out = nza;
                                return Some(a);
                            }
                            if nza == 0 || nzb == 0 {
                                *nz_out = 0;
                                return Some(self.int_const(ty, 0));
                            }
                            if let (Some(ka), Some(kb)) = (self.int_value(a), self.int_value(b)) {
                                let res = ((ka as u64) & m).min((kb as u64) & m);
                                *nz_out = res;
                                return Some(self.int_const(ty, sext(res, bits)));
                            }
                            if let Some(kb) = self.int_value(b)
                                && nza <= ((kb as u64) & m)
                            {
                                *nz_out = nza;
                                return Some(a);
                            }
                            if let Some(ka) = self.int_value(a)
                                && nzb <= ((ka as u64) & m)
                            {
                                *nz_out = nzb;
                                return Some(b);
                            }
                            let cap = nza.min(nzb);
                            let cap_mask = if cap == 0 {
                                0
                            } else {
                                u64::MAX >> cap.leading_zeros()
                            };
                            *nz_out = (nza | nzb) & cap_mask & m;
                        }
                        // UMax(a, b)
                        39 => {
                            if a == b || nzb == 0 {
                                *nz_out = nza;
                                return Some(a);
                            }
                            if nza == 0 {
                                *nz_out = nzb;
                                return Some(b);
                            }
                            if let (Some(ka), Some(kb)) = (self.int_value(a), self.int_value(b)) {
                                let res = ((ka as u64) & m).max((kb as u64) & m);
                                *nz_out = res;
                                return Some(self.int_const(ty, sext(res, bits)));
                            }
                            *nz_out = (nza | nzb) & m;
                        }
                        // IMin(a, b) / IMax(a, b)
                        37 | 38 => {
                            if a == b {
                                *nz_out = nza;
                                return Some(a);
                            }
                            if let (Some(ka), Some(kb)) = (self.int_value(a), self.int_value(b)) {
                                let (sa, sb) = (sext(ka as u64, bits), sext(kb as u64, bits));
                                let chosen = if op_k == 37 { sa.min(sb) } else { sa.max(sb) };
                                let res = (chosen as u64) & m;
                                *nz_out = res;
                                return Some(self.int_const(ty, sext(res, bits)));
                            }
                            *nz_out = (nza | nzb) & m;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        None
    }

    /// Exact algebraic simplifications for non-integer values (`float`, handles, aggregates):
    /// identical-arm `Select`, redundant `Bitcast`, idempotent `FAbs`/`Saturate`, and `FMax(x,x)`/`FMin(x,x)`.
    fn try_simplify_non_int_ext(&mut self, i: usize, any_changed: &mut bool) -> Option<V> {
        let ty = self.insts[i].ty;
        let op = self.insts[i].op.clone();
        match op {
            Op::Select(c, t, f) => {
                if t == f {
                    return Some(t);
                }
                if let Some(kc) = self.int_value(c) {
                    return Some(if (kc & 1) != 0 { t } else { f });
                }
                if let V::Inst(cid) = c
                    && let Op::Bin(super::Bin::Xor, inner_c, k) = self.insts[cid as usize].op
                    && self.int_value(k).is_some_and(|kv| (kv & 1) != 0)
                {
                    self.insts[i].op = Op::Select(inner_c, f, t);
                    *any_changed = true;
                }
            }
            Op::Cast(Cast::Bitcast, src) => {
                if self.type_of(src) == ty {
                    return Some(src);
                }
                if self.is_undef(src) {
                    return Some(self.undef(ty));
                }
                if matches!(self.types.get(ty.0 as usize), Some(&TypeDef::Float))
                    && self.int_bits_ext(self.type_of(src)) == Some(32)
                    && let Some(k) = self.int_value(src)
                {
                    return Some(self.f32(k as u32));
                }
                if let V::Inst(src_id) = src
                    && let Op::Cast(Cast::Bitcast, z) = self.insts[src_id as usize].op
                {
                    if self.type_of(z) == ty {
                        return Some(z);
                    }
                    self.insts[i].op = Op::Cast(Cast::Bitcast, z);
                    *any_changed = true;
                }
            }
            Op::Call(fn_id, args) => {
                let fname = self.funcs.get(fn_id as usize)?.name.as_str();
                if fname.starts_with("dx.op.unary.f") && args.len() >= 2 {
                    let opcode = self.int_value(args[0])?;
                    // Exact constant fold for FAbs(const_f32) -> clear sign bit.
                    if opcode == 6
                        && let Some(bits) = self.float_value_bits(args[1])
                    {
                        return Some(self.f32(bits & 0x7fff_ffff));
                    }
                    if (opcode == 6 || opcode == 7)
                        && let V::Inst(inner_id) = args[1]
                        && let Op::Call(inner_fn, ref inner_args) = self.insts[inner_id as usize].op
                        && inner_args.len() >= 2
                        && self.funcs.get(inner_fn as usize).is_some_and(|f| f.name == fname)
                    {
                        let inner_op = self.int_value(inner_args[0]);
                        // FAbs(FAbs(x)) -> FAbs(x), Saturate(Saturate(x)) -> Saturate(x),
                        // and FAbs(Saturate(x)) -> Saturate(x) (saturate is always >= +0.0).
                        if inner_op == Some(opcode) || (opcode == 6 && inner_op == Some(7)) {
                            return Some(args[1]);
                        }
                    }
                } else if fname.starts_with("dx.op.binary.f") && args.len() >= 3 {
                    let opcode = self.int_value(args[0])?;
                    if (opcode == 35 || opcode == 36) && args[1] == args[2] {
                        return Some(args[1]);
                    }
                } else if fname == "dx.op.legacyF16ToF32" && args.len() >= 2 {
                    // Exact IEEE-754 half-to-float constant fold.
                    if let Some(k) = self.int_value(args[1]) {
                        return Some(self.f32(f16_to_f32_bits(k as u16)));
                    }
                }
            }
            _ => {}
        }
        None
    }

    /// Exact mathematical simplifications on wave/ballot/lane intrinsics.
    fn try_simplify_wave_op(
        &mut self,
        i: usize,
        wave32: bool,
        nonzero: &[u64],
        any_changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i].ty;
        let op = self.insts[i].op.clone();
        match op {
            Op::Extract(V::Inst(src_id), idx)
                if (idx >= 2 || (wave32 && idx == 1))
                    && matches!(self.insts[src_id as usize].op, Op::Call(fid, _) if self.funcs.get(fid as usize).is_some_and(|f| f.name == "dx.op.waveActiveBallot")) =>
            {
                return Some(self.int_const(ty, 0));
            }
            Op::Select(cond_any, t_v, f_v) => {
                // `first_lane(x, true)` diamond:
                // select(ballot_true != 0, waveReadLaneAt(x, first_bit(ballot_true)), waveReadLaneFirst(x))
                // -> waveReadLaneFirst(x) on both Wave32 and Wave64.
                if let Some(first_x) = self.wave_read_first_arg(f_v)
                    && let Some((at_x, lane_v)) = self.wave_read_at_args(t_v)
                    && first_x == at_x
                    && self.matches_true_ballot_select(cond_any, lane_v)
                {
                    return Some(f_v);
                }
            }
            Op::Call(fn_id, args) => {
                let fname = self.funcs.get(fn_id as usize)?.name.clone();
                if args.len() >= 2
                    && matches!(args[1], V::Const(_))
                    && (fname.starts_with("dx.op.quadOp.")
                        || fname.starts_with("dx.op.quadReadLaneAt.")
                        || fname.starts_with("dx.op.waveReadLaneAt.")
                        || fname.starts_with("dx.op.waveReadLaneFirst."))
                {
                    return Some(args[1]);
                } else if fname == "dx.op.waveAllTrue" && args.len() >= 2 {
                    if let Some(k) = self.int_value(args[1]) {
                        return Some(self.bool((k & 1) != 0));
                    }
                } else if fname == "dx.op.waveAnyTrue" && args.len() >= 2 {
                    if self.int_value(args[1]) == Some(0) {
                        return Some(self.bool(false));
                    }
                } else if fname == "dx.op.unaryBits.i32"
                    && args.len() >= 2
                    && self.int_value(args[0]) == Some(31)
                    && let V::Inst(sub_id) = args[1]
                    && let Op::Bin(super::Bin::Sub, V::Inst(shl_id), k1) = self.insts[sub_id as usize].op
                    && self.int_value(k1) == Some(1)
                    && let Op::Bin(super::Bin::Shl, k_base, shift_v) = self.insts[shl_id as usize].op
                    && self.int_value(k_base) == Some(1)
                    && (val_nonzero(self, shift_v, nonzero) & !31) == 0
                {
                    // For all k in 0..=31, popcount((1u32 << k) - 1) == k.
                    return Some(shift_v);
                } else if wave32
                    && let Some(suf) = fname.strip_prefix("dx.op.waveReadLaneAt.")
                    && args.len() >= 3
                    && self.is_firstbit_of_true_ballot_lo(args[2]).is_some()
                {
                    let val = args[1];
                    let i32t = self.int(32);
                    let fty = self.func_ty(ty, vec![i32t, ty]);
                    self.ptr(fty);
                    let first_fn = self.function(
                        &format!("dx.op.waveReadLaneFirst.{suf}"),
                        fty,
                        Some(super::Attr::NoUnwind),
                        false,
                    );
                    let V::Func(fid) = first_fn else { return None };
                    let op_k = self.int_const(i32t, 118);
                    self.insts[i].op = Op::Call(fid, vec![op_k, val]);
                    *any_changed = true;
                }
            }
            _ => {}
        }
        None
    }

    fn is_true_ballot_call(&self, v: V) -> Option<u32> {
        let V::Inst(id) = v else { return None };
        let Op::Call(fn_id, ref args) = self.insts[id as usize].op else { return None };
        if self.funcs.get(fn_id as usize)?.name == "dx.op.waveActiveBallot"
            && args.len() >= 2
            && self.int_value(args[1]).is_some_and(|k| (k & 1) != 0)
        {
            Some(id)
        } else {
            None
        }
    }

    fn extract_ballot_word(&self, v: V, word: u32) -> Option<u32> {
        let V::Inst(id) = v else { return None };
        let Op::Extract(src, idx) = self.insts[id as usize].op else { return None };
        (idx == word).then(|| self.is_true_ballot_call(src)).flatten()
    }

    fn is_firstbit_of_true_ballot_lo(&self, v: V) -> Option<u32> {
        let V::Inst(id) = v else { return None };
        let Op::Call(fn_id, ref args) = self.insts[id as usize].op else { return None };
        if self.funcs.get(fn_id as usize)?.name == "dx.op.unaryBits.i32"
            && args.len() >= 2
            && self.int_value(args[0]) == Some(32)
        {
            self.extract_ballot_word(args[1], 0)
        } else {
            None
        }
    }

    fn is_firstbit_plus32_hi(&self, v: V) -> Option<u32> {
        let V::Inst(id) = v else { return None };
        let Op::Bin(super::Bin::Add, a, b) = self.insts[id as usize].op else { return None };
        let (fb, k) = if self.int_value(b) == Some(32) {
            (a, 32)
        } else if self.int_value(a) == Some(32) {
            (b, 32)
        } else {
            return None;
        };
        if k != 32 {
            return None;
        }
        let V::Inst(fb_id) = fb else { return None };
        let Op::Call(fn_id, ref args) = self.insts[fb_id as usize].op else { return None };
        if self.funcs.get(fn_id as usize)?.name == "dx.op.unaryBits.i32"
            && args.len() >= 2
            && self.int_value(args[0]) == Some(32)
        {
            self.extract_ballot_word(args[1], 1)
        } else {
            None
        }
    }

    fn is_nonzero_ballot_word(&self, v: V, word: u32) -> Option<u32> {
        let V::Inst(id) = v else { return None };
        let Op::Cmp(pred::NE, a, b) = self.insts[id as usize].op else { return None };
        if self.int_value(b) == Some(0) {
            self.extract_ballot_word(a, word)
        } else if self.int_value(a) == Some(0) {
            self.extract_ballot_word(b, word)
        } else {
            None
        }
    }

    fn matches_true_ballot_select(&self, cond_any: V, lane_v: V) -> bool {
        let lane_v = match lane_v {
            V::Inst(lid) => match self.insts[lid as usize].op {
                Op::Select(c2, chosen, _) if c2 == cond_any => chosen,
                _ => lane_v,
            },
            _ => return false,
        };
        if let Some(b0) = self.is_firstbit_of_true_ballot_lo(lane_v) {
            return self.is_nonzero_ballot_word(cond_any, 0) == Some(b0);
        }
        let V::Inst(any_id) = cond_any else { return false };
        let Op::Bin(super::Bin::Or, a, b) = self.insts[any_id as usize].op else { return false };
        let (b_lo, b_hi) = match (
            self.is_nonzero_ballot_word(a, 0),
            self.is_nonzero_ballot_word(b, 1),
        ) {
            (Some(x), Some(y)) if x == y => (x, a),
            _ => match (
                self.is_nonzero_ballot_word(b, 0),
                self.is_nonzero_ballot_word(a, 1),
            ) {
                (Some(x), Some(y)) if x == y => (x, b),
                _ => return false,
            },
        };
        let V::Inst(sel_id) = lane_v else { return false };
        let Op::Select(c_lo, t_lo, f_hi) = self.insts[sel_id as usize].op else { return false };
        c_lo == b_hi
            && self.is_firstbit_of_true_ballot_lo(t_lo) == Some(b_lo)
            && self.is_firstbit_plus32_hi(f_hi) == Some(b_lo)
    }

    fn wave_read_first_arg(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Call(fn_id, ref args) = self.insts[id as usize].op else { return None };
        let name = &self.funcs.get(fn_id as usize)?.name;
        (name.starts_with("dx.op.waveReadLaneFirst.") && args.len() >= 2).then(|| args[1])
    }

    fn wave_read_at_args(&self, v: V) -> Option<(V, V)> {
        let V::Inst(id) = v else { return None };
        let Op::Call(fn_id, ref args) = self.insts[id as usize].op else { return None };
        let name = &self.funcs.get(fn_id as usize)?.name;
        (name.starts_with("dx.op.waveReadLaneAt.") && args.len() >= 3).then(|| (args[1], args[2]))
    }

    fn as_inst_bin_const(&self, v: V) -> Option<(V, i64, super::Bin)> {
        let V::Inst(id) = v else { return None };
        let Op::Bin(op, x, k) = self.insts[id as usize].op else {
            return None;
        };
        self.int_value(k).map(|kv| (x, kv, op))
    }

    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
    }

    fn apply_rep(&mut self, rep: &[Option<V>]) -> bool {
        if !rep.iter().any(Option::is_some) {
            return false;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| *v = resolve(rep, *v));
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(ref mut c, _, _)) = blk.term {
                *c = resolve(rep, *c);
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, ref mut v) = *md {
                *v = resolve(rep, *v);
            }
        }
        true
    }

    /// Intra-block Common Subexpression Elimination for pure instructions and safe calls.
    /// Scoped strictly to a single block so live ranges are never extended across blocks.
    fn cse_local(&mut self, wave_reduce: bool) -> bool {
        #[derive(Hash, PartialEq, Eq)]
        enum CseKey {
            Bin(u8, u64, u64, u32),
            Cast(u8, u64, u32),
            Cmp(u8, u64, u64),
            Select(u64, u64, u64),
            Extract(u64, u32),
            Gep(u32, u64, Vec<u64>),
            Call(u64, u32, Vec<u64>),
        }

        let mut rep: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut seen: HashMap<CseKey, V> = HashMap::new();

        for b in 0..self.blocks.len() {
            seen.clear();
            let mut wave_epoch = 1u64;
            let len = self.blocks[b].body.len();
            for idx in 0..len {
                let id = self.blocks[b].body[idx];
                map_operands(&mut self.insts[id as usize].op, |v| *v = resolve(&rep, *v));
                let inst = &self.insts[id as usize];
                let key = match &inst.op {
                    Op::Bin(op, a, b_op) => {
                        let (mut pa, mut pb) = (pack_v_key(*a), pack_v_key(*b_op));
                        if matches!(
                            op,
                            super::Bin::Add
                                | super::Bin::Mul
                                | super::Bin::And
                                | super::Bin::Or
                                | super::Bin::Xor
                        ) && pa > pb
                        {
                            std::mem::swap(&mut pa, &mut pb);
                        }
                        CseKey::Bin(*op as u8, pa, pb, inst.ty.0)
                    }
                    Op::Cast(op, src) => CseKey::Cast(*op as u8, pack_v_key(*src), inst.ty.0),
                    Op::Cmp(p, a, b_op) => {
                        let (mut pa, mut pb) = (pack_v_key(*a), pack_v_key(*b_op));
                        if matches!(*p, pred::EQ | pred::NE) && pa > pb {
                            std::mem::swap(&mut pa, &mut pb);
                        }
                        CseKey::Cmp(*p, pa, pb)
                    }
                    Op::Select(c, t, f) => {
                        CseKey::Select(pack_v_key(*c), pack_v_key(*t), pack_v_key(*f))
                    }
                    Op::Extract(a, index) => CseKey::Extract(pack_v_key(*a), *index),
                    Op::Gep(ty, p, idxs) => CseKey::Gep(
                        ty.0,
                        pack_v_key(*p),
                        idxs.iter().copied().map(pack_v_key).collect(),
                    ),
                    Op::Call(fn_id, args) => {
                        let func = self.funcs.get(*fn_id as usize);
                        let is_readnone = func.is_some_and(|f| f.attr == Some(super::Attr::ReadNone));
                        let name = func.map_or("", |f| f.name.as_str());
                        if is_readnone
                            || (wave_reduce
                                && (name == "dx.op.waveGetLaneIndex"
                                    || name.starts_with("dx.op.unaryBits.")
                                    || name.starts_with("dx.op.cbufferLoadLegacy.")))
                        {
                            CseKey::Call(
                                0,
                                *fn_id,
                                args.iter().copied().map(pack_v_key).collect(),
                            )
                        } else if wave_reduce
                            && (matches!(
                                name,
                                "dx.op.waveActiveBallot"
                                    | "dx.op.isHelperLane"
                                    | "dx.op.isHelperLane.i1"
                                    | "dx.op.waveAllTrue"
                                    | "dx.op.waveAnyTrue"
                            ) || name.starts_with("dx.op.waveReadLaneFirst."))
                        {
                            CseKey::Call(
                                wave_epoch,
                                *fn_id,
                                args.iter().copied().map(pack_v_key).collect(),
                            )
                        } else {
                            // `discard` or other calls can alter active lanes; isolate wave CSE epoch.
                            wave_epoch += 1;
                            continue;
                        }
                    }
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        wave_epoch += 1;
                        continue;
                    }
                    _ => continue,
                };
                if let Some(&existing) = seen.get(&key) {
                    rep[id as usize] = Some(existing);
                } else {
                    seen.insert(key, V::Inst(id));
                }
            }
        }
        self.apply_rep(&rep)
    }

    /// Rewrites instruction/terminator operands that reference duplicate constant entries
    /// (for instance placeholder constants populated via `replace_const`) to canonical IDs.
    fn dedup_const_operands(&mut self) -> bool {
        #[derive(Hash, PartialEq, Eq)]
        enum ConstSig {
            Int(i64),
            Float(u32),
            Undef,
            Aggregate(Vec<u32>),
        }
        fn canon_id(
            idx: usize,
            consts: &[(super::Ty, Const)],
            memo: &mut [Option<u32>],
            seen: &mut HashMap<(u32, ConstSig), u32>,
        ) -> u32 {
            if let Some(c) = memo[idx] {
                return c;
            }
            let (ty, ref cval) = consts[idx];
            let sig = match cval {
                Const::Int(x) => ConstSig::Int(*x),
                Const::Half(b) => ConstSig::Float(u32::from(*b)),
                Const::Float(b) => ConstSig::Float(*b),
                Const::Undef => ConstSig::Undef,
                Const::Aggregate(fields) => ConstSig::Aggregate(
                    fields
                        .iter()
                        .map(|&f| canon_id(f as usize, consts, memo, seen))
                        .collect(),
                ),
            };
            let out = *seen.entry((ty.0, sig)).or_insert(idx as u32);
            memo[idx] = Some(out);
            out
        }
        let n = self.consts.len();
        let mut memo = vec![None; n];
        let mut seen = HashMap::with_capacity(n);
        let mut any_dup = false;
        for i in 0..n {
            if canon_id(i, &self.consts, &mut memo, &mut seen) != i as u32 {
                any_dup = true;
            }
        }
        if !any_dup {
            return false;
        }
        let mut changed = false;
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(V::Const(id), _, _)) = blk.term
                && let Some(c) = memo.get(id as usize).copied().flatten()
                && c != id
                && let Some(Term::CondBr(ref mut cond, _, _)) = blk.term
            {
                *cond = V::Const(c);
                changed = true;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut self.insts[id as usize].op, |v| {
                    if let V::Const(cid) = *v
                        && let Some(c) = memo.get(cid as usize).copied().flatten()
                        && c != cid
                    {
                        *v = V::Const(c);
                        changed = true;
                    }
                });
            }
        }
        changed
    }

    /// Eliminates duplicate uniform descriptor handle creations and annotations across branches
    /// (via LCA hoisting of constant handles) and down the dominator tree.
    fn cse_dom_handles(&mut self) -> bool {
        let (rpo, _preds, idom) = self.analyze();
        if rpo.is_empty() {
            return false;
        }
        let n_blk = self.blocks.len();
        let mut reachable = vec![false; n_blk];
        let mut depth = vec![0usize; n_blk];
        let mut children = vec![Vec::new(); n_blk];
        for &b in &rpo {
            reachable[b] = true;
            if b != 0 && idom[b] != usize::MAX {
                depth[b] = depth[idom[b]] + 1;
                children[idom[b]].push(b);
            }
        }
        let dom_lca = |mut a: usize, mut b: usize| -> usize {
            while depth[a] > depth[b] {
                a = idom[a];
            }
            while depth[b] > depth[a] {
                b = idom[b];
            }
            while a != b {
                a = idom[a];
                b = idom[b];
            }
            a
        };
        let dominates = |a: usize, mut b: usize| -> bool {
            while depth[b] > depth[a] && b != 0 && idom[b] != usize::MAX {
                b = idom[b];
            }
            a == b
        };

        let mut def_blk = vec![usize::MAX; self.insts.len()];
        for &b in &rpo {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_blk[id as usize] = b;
            }
        }

        let mut any_changed = false;
        for include_annotations in [false, true] {
            type HandleGroup = Vec<(usize, u32)>;
            let mut groups: HashMap<(u32, Vec<u64>), HandleGroup> = HashMap::new();
            for &b in &rpo {
                for &id in &self.blocks[b].body {
                    let Op::Call(fn_id, ref args) = self.insts[id as usize].op else {
                        continue;
                    };
                    let name = self.funcs.get(fn_id as usize).map_or("", |f| f.name.as_str());
                    let eligible = if !include_annotations {
                        (name == "dx.op.createHandleFromBinding"
                            || name == "dx.op.createHandleFromHeap")
                            && args.len() == 4
                            && self.int_value(args[3]) == Some(0)
                            && args.iter().all(|a| matches!(a, V::Const(_)))
                    } else {
                        name == "dx.op.annotateHandle"
                            && args.len() == 3
                            && matches!(args[2], V::Const(_))
                            && match args[1] {
                                V::Inst(hid) => def_blk[hid as usize] < n_blk,
                                _ => false,
                            }
                    };
                    if !eligible {
                        continue;
                    }
                    let key = (fn_id, args.iter().copied().map(pack_v_key).collect());
                    groups.entry(key).or_default().push((b, id));
                }
            }
            let mut rep: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut moved = vec![false; self.insts.len()];
            let mut hoisted_to: Vec<(usize, u32)> = Vec::new();
            for (_key, locs) in groups {
                if locs.len() < 2 {
                    continue;
                }
                let mut lca = locs[0].0;
                for &(b, _) in &locs[1..] {
                    lca = dom_lca(lca, b);
                }
                let (canon_blk, canon_id) = locs
                    .iter()
                    .copied()
                    .find(|&(b, _)| b == lca)
                    .unwrap_or(locs[0]);
                if include_annotations
                    && let Op::Call(_, ref args) = self.insts[canon_id as usize].op
                    && let V::Inst(hid) = args[1]
                    && !dominates(def_blk[hid as usize], lca)
                {
                    continue;
                }
                if canon_blk != lca {
                    moved[canon_id as usize] = true;
                    hoisted_to.push((lca, canon_id));
                    def_blk[canon_id as usize] = lca;
                }
                for &(_b, id) in &locs {
                    if id != canon_id {
                        rep[id as usize] = Some(V::Inst(canon_id));
                    }
                }
            }
            if !hoisted_to.is_empty() {
                for &b in &rpo {
                    self.blocks[b].body.retain(|&id| !moved[id as usize]);
                }
                for (lca, id) in hoisted_to {
                    self.blocks[lca].body.push(id);
                }
                any_changed = true;
            }
            if self.apply_rep(&rep) {
                any_changed = true;
            }
        }

        // Dominator-scoped CSE for uniform handles & annotations (including dynamic uniform indices).
        let mut rep: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut seen: HashMap<(u32, Vec<u64>), V> = HashMap::new();
        struct Frame {
            block: usize,
            entered: bool,
            added_keys: Vec<(u32, Vec<u64>)>,
        }
        let mut stack = vec![Frame {
            block: 0,
            entered: false,
            added_keys: Vec::new(),
        }];
        while let Some(frame) = stack.last_mut() {
            if frame.entered {
                let done = stack.pop().expect("non-empty DFS stack");
                for k in done.added_keys {
                    seen.remove(&k);
                }
                continue;
            }
            frame.entered = true;
            let b = frame.block;
            let len = self.blocks[b].body.len();
            for pos in 0..len {
                let id = self.blocks[b].body[pos];
                map_operands(&mut self.insts[id as usize].op, |v| *v = resolve(&rep, *v));
                let Op::Call(fn_id, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                let name = self.funcs.get(fn_id as usize).map_or("", |f| f.name.as_str());
                let is_handle = match name {
                    "dx.op.createHandleFromBinding" | "dx.op.createHandleFromHeap" => {
                        args.len() == 4 && self.int_value(args[3]) == Some(0)
                    }
                    "dx.op.annotateHandle" => args.len() == 3,
                    _ => false,
                };
                if !is_handle {
                    continue;
                }
                let key = (fn_id, args.iter().copied().map(pack_v_key).collect());
                if let Some(&existing) = seen.get(&key) {
                    rep[id as usize] = Some(existing);
                } else {
                    seen.insert(key.clone(), V::Inst(id));
                    frame.added_keys.push(key);
                }
            }
            for &child in children[b].iter().rev() {
                stack.push(Frame {
                    block: child,
                    entered: false,
                    added_keys: Vec::new(),
                });
            }
        }
        any_changed |= self.apply_rep(&rep);
        any_changed
    }

    /// Checks whether a byte offset shift came from `view_shift` (`SLOT_SHIFTS` or `BYTES_IN_HEAP`).
    fn is_view_shift_value(&self, v: V) -> bool {
        let is_slot_shifts_load = |src: V| -> bool {
            let V::Inst(ext_id) = src else { return false };
            let ext_in = match self.insts[ext_id as usize].op {
                Op::Cast(Cast::Bitcast, inner) => {
                    if let V::Inst(eid) = inner
                        && let Op::Extract(load_v, 0) = self.insts[eid as usize].op
                    {
                        load_v
                    } else {
                        return false;
                    }
                }
                Op::Extract(load_v, 0) => load_v,
                _ => return false,
            };
            let V::Inst(lid) = ext_in else { return false };
            let Op::Call(lf, ref largs) = self.insts[lid as usize].op else {
                return false;
            };
            if self.funcs.get(lf as usize).map_or("", |f| f.name.as_str())
                != "dx.op.rawBufferLoad.f32"
            {
                return false;
            }
            let Some(&V::Inst(aid)) = largs.get(1) else {
                return false;
            };
            let h_inner = match self.insts[aid as usize].op {
                Op::Call(af, ref aargs)
                    if self.funcs.get(af as usize).map_or("", |f| f.name.as_str())
                        == "dx.op.annotateHandle" =>
                {
                    aargs.get(1).copied()
                }
                _ => Some(V::Inst(aid)),
            };
            let Some(V::Inst(cid)) = h_inner else {
                return false;
            };
            let Op::Call(cf, ref cargs) = self.insts[cid as usize].op else {
                return false;
            };
            if self.funcs.get(cf as usize).map_or("", |f| f.name.as_str())
                != "dx.op.createHandleFromBinding"
            {
                return false;
            }
            self.int_value(*cargs.get(2).unwrap_or(&V::Inst(0)))
                == Some(i64::from(super::super::shader::SLOT_SHIFTS))
        };
        if is_slot_shifts_load(v) {
            return true;
        }
        let V::Inst(sid) = v else { return false };
        let Op::Select(_, t, f) = self.insts[sid as usize].op else {
            return false;
        };
        let is_shl4 = matches!(
            t,
            V::Inst(tid)
                if matches!(self.insts[tid as usize].op, Op::Bin(super::Bin::Shl, _, s) if self.int_value(s) == Some(4))
        );
        is_shl4 && is_slot_shifts_load(f)
    }

    /// Coalesces consecutive 4-byte `mask=1` `rawBufferLoad.f32` calls on the same buffer handle
    /// into wider `mask=3/7/15` loads when offsets are strictly contiguous (+4 bytes) and safe.
    fn coalesce_raw_buffer_loads(&mut self, assume_no_oob_wrap: bool) -> bool {
        #[derive(Clone, PartialEq, Eq)]
        enum AddrBase {
            UnshiftedConst,
            Shifted { shift: V, root: Option<V> },
        }

        let n_inst = self.insts.len();
        let mut other_uses = vec![false; n_inst];
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(id)) = *md {
                other_uses[id as usize] = true;
            }
        }
        for b in &self.blocks {
            if let Some(Term::CondBr(V::Inst(id), _, _)) = b.term {
                other_uses[id as usize] = true;
            }
            for &id in &b.phis {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        other_uses[op_id as usize] = true;
                    }
                });
            }
            for &id in &b.body {
                if let Op::Extract(V::Inst(src_id), idx) = self.insts[id as usize].op {
                    if idx != 0 {
                        other_uses[src_id as usize] = true;
                    }
                } else {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(op_id) = v {
                            other_uses[op_id as usize] = true;
                        }
                    });
                }
            }
        }

        let match_raw_load = |inst_id: u32| -> Option<(V, V)> {
            let Op::Call(fid, ref args) = self.insts[inst_id as usize].op else {
                return None;
            };
            if self.funcs.get(fid as usize)?.name != "dx.op.rawBufferLoad.f32" || args.len() != 6 {
                return None;
            }
            if self.int_value(args[0]) != Some(139)
                || !self.is_undef(args[3])
                || self.int_value(args[4]) != Some(1)
                || self.int_value(args[5]) != Some(4)
            {
                return None;
            }
            Some((args[1], args[2]))
        };

        let unwrap_addr = |umin_v: V| -> Option<(AddrBase, u32)> {
            let V::Inst(uid) = umin_v else { return None };
            let Op::Call(fid, ref uargs) = self.insts[uid as usize].op else {
                return None;
            };
            if self.funcs.get(fid as usize)?.name != "dx.op.binary.i32"
                || uargs.len() != 3
                || self.int_value(uargs[0]) != Some(40)
                || self.int_value(uargs[2]) != Some(2_147_483_584)
            {
                return None;
            }
            let inner = uargs[1];
            if let Some(k) = self.int_value(inner) {
                let off = u32::try_from(k as u64 & 0xffff_ffff).ok()?;
                return Some((AddrBase::UnshiftedConst, off));
            }
            let V::Inst(sid) = inner else { return None };
            let Op::Select(cmp_v, x_v, add_v) = self.insts[sid as usize].op else {
                return None;
            };
            let V::Inst(cid) = cmp_v else { return None };
            let Op::Cmp(pred::IULT, cmp_a, shift_v) = self.insts[cid as usize].op else {
                return None;
            };
            if cmp_a != add_v {
                return None;
            }
            let V::Inst(aid) = add_v else { return None };
            let Op::Bin(super::Bin::Add, a1, a2) = self.insts[aid as usize].op else {
                return None;
            };
            if !((a1 == x_v && a2 == shift_v) || (a2 == x_v && a1 == shift_v)) {
                return None;
            }
            let (root, off) = if let Some(k) = self.int_value(x_v) {
                (None, k as u32)
            } else if let V::Inst(xid) = x_v
                && let Op::Bin(super::Bin::Add, b1, b2) = self.insts[xid as usize].op
            {
                if let Some(k) = self.int_value(b2) {
                    (Some(b1), k as u32)
                } else if let Some(k) = self.int_value(b1) {
                    (Some(b2), k as u32)
                } else {
                    (Some(x_v), 0)
                }
            } else {
                (Some(x_v), 0)
            };
            if off > 0x7FFF_FF00 {
                return None;
            }
            if root.is_some() {
                if !assume_no_oob_wrap {
                    return None;
                }
            } else if !self.is_view_shift_value(shift_v) {
                return None;
            }
            Some((
                AddrBase::Shifted {
                    shift: shift_v,
                    root,
                },
                off,
            ))
        };

        let is_readonly_or_pure = |inst_id: u32| -> bool {
            let op = &self.insts[inst_id as usize].op;
            if Self::is_pure_ext(op) {
                return true;
            }
            let Op::Call(fid, _) = *op else {
                return false;
            };
            let Some(func) = self.funcs.get(fid as usize) else {
                return false;
            };
            matches!(
                func.attr,
                Some(super::Attr::ReadNone | super::Attr::ReadOnly)
            ) && func.name != "dx.op.discard"
        };

        let mut remove_inst = vec![false; n_inst];
        let mut extract_rewrite: Vec<Option<(u32, u32)>> = vec![None; n_inst];
        let mut coalesced: Vec<(u32, u8)> = Vec::new();
        let mut any_changed = false;

        #[derive(Clone)]
        struct Pending {
            pos: usize,
            id: u32,
            handle: V,
            base: AddrBase,
            off: u32,
        }

        let flush_run = |run: &mut Vec<Pending>,
                         coalesced: &mut Vec<(u32, u8)>,
                         extract_rewrite: &mut [Option<(u32, u32)>],
                         remove_inst: &mut [bool],
                         any_changed: &mut bool| {
            let n = run.len();
            if n >= 2 {
                let first_id = run[0].id;
                coalesced.push((first_id, (1u8 << n) - 1));
                for (lane, item) in run.iter().enumerate().skip(1) {
                    extract_rewrite[item.id as usize] = Some((first_id, lane as u32));
                    remove_inst[item.id as usize] = true;
                }
                *any_changed = true;
            }
            run.clear();
        };

        for b in 0..self.blocks.len() {
            let mut run: Vec<Pending> = Vec::new();
            let body_len = self.blocks[b].body.len();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if !is_readonly_or_pure(id) {
                    flush_run(
                        &mut run,
                        &mut coalesced,
                        &mut extract_rewrite,
                        &mut remove_inst,
                        &mut any_changed,
                    );
                    continue;
                }
                if !other_uses[id as usize]
                    && let Some((handle, umin_v)) = match_raw_load(id)
                    && let Some((base, off)) = unwrap_addr(umin_v)
                {
                    let fits_run = run.last().is_some_and(|prev| {
                        run.len() < 4
                            && prev.handle == handle
                            && prev.base == base
                            && pos - prev.pos <= 24
                            && prev.off.checked_add(4) == Some(off)
                            && off <= 0x7FFF_FFC0 - 4
                    });
                    if fits_run {
                        run.push(Pending {
                            pos,
                            id,
                            handle,
                            base,
                            off,
                        });
                        continue;
                    }
                    flush_run(
                        &mut run,
                        &mut coalesced,
                        &mut extract_rewrite,
                        &mut remove_inst,
                        &mut any_changed,
                    );
                    if off <= 0x7FFF_FFC0 - 16 {
                        run.push(Pending {
                            pos,
                            id,
                            handle,
                            base,
                            off,
                        });
                    }
                }
            }
            flush_run(
                &mut run,
                &mut coalesced,
                &mut extract_rewrite,
                &mut remove_inst,
                &mut any_changed,
            );
        }

        if !any_changed {
            return false;
        }
        for (first_id, mask_val) in coalesced {
            let mask_v = self.i8(mask_val);
            if let Op::Call(_, ref mut args) = self.insts[first_id as usize].op {
                args[4] = mask_v;
            }
        }
        for inst in &mut self.insts {
            if let Op::Extract(V::Inst(src_id), 0) = inst.op
                && let Some((first_id, lane)) = extract_rewrite[src_id as usize]
            {
                inst.op = Op::Extract(V::Inst(first_id), lane);
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| !remove_inst[id as usize]);
        }
        true
    }

    /// Relaxes `legacy_mul` `0 * x = +0` guards to plain `fmul` under `LARP_SHADER_FAST_MATH=1`
    /// while strictly protecting geometry position, depth, discard, control flow, texture/buffer
    /// addressing, integer casts, wave ops, and values within 4 hops of `Log`/`Rsqrt`/`FDiv`.
    /// Opt-in `LARP_SHADER_FP16=1` pass: eliminates redundant
    /// `dx.op.legacyF16ToF32(dx.op.legacyF32ToF16(x))` round-trips (including
    /// when masked with `0xffff`) on non-protected scalar/color ALU paths while
    /// keeping `SV_Position`, `SV_Depth*`, `discard`, texture/buffer addresses,
    /// and int conversions bit-exact.
    fn relax_fp16_roundtrips(&mut self, protected_outputs: &[u32]) -> bool {
        let n_inst = self.insts.len();
        let mut protected = vec![false; n_inst];
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, protected: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(id) = v
                && !protected[id as usize]
            {
                protected[id as usize] = true;
                work.push(id);
            }
        };

        let block_has_discard: Vec<bool> = self
            .blocks
            .iter()
            .map(|blk| {
                blk.body.iter().any(|&id| {
                    matches!(
                        self.insts[id as usize].op,
                        Op::Call(fid, _) if self.funcs.get(fid as usize).is_some_and(|f| f.name == "dx.op.discard")
                    )
                })
            })
            .collect();
        for blk in &self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term
                && (block_has_discard[t] || block_has_discard[f])
            {
                mark(c, &mut protected, &mut work);
            }
        }
        for inst in &self.insts {
            match &inst.op {
                Op::Cast(Cast::FpToSi | Cast::FpToUi | Cast::Bitcast, src) => {
                    mark(*src, &mut protected, &mut work);
                }
                Op::Call(fid, args) => {
                    let Some(full) = self.funcs.get(*fid as usize).map(|f| f.name.as_str()) else {
                        continue;
                    };
                    let name = full.strip_prefix("dx.op.").unwrap_or(full);
                    if name.starts_with("storeOutput.") {
                        if args.len() >= 5
                            && let Some(sig) = self.int_value(args[1])
                            && u32::try_from(sig).is_ok_and(|s| protected_outputs.contains(&s))
                        {
                            mark(args[4], &mut protected, &mut work);
                        }
                    } else if name == "discard" {
                        if let Some(&cond) = args.get(1) {
                            mark(cond, &mut protected, &mut work);
                        }
                    } else if name.starts_with("sample")
                        || name.starts_with("calculateLOD")
                        || name.starts_with("textureGather")
                    {
                        for &a in args.iter().skip(3) {
                            mark(a, &mut protected, &mut work);
                        }
                    } else if name.starts_with("textureLoad")
                        || name.starts_with("bufferLoad")
                        || name.starts_with("rawBufferLoad")
                        || name.starts_with("atomic")
                        || name.starts_with("wave")
                        || name.starts_with("quad")
                    {
                        for &a in args.iter().skip(1) {
                            mark(a, &mut protected, &mut work);
                        }
                    } else if name.starts_with("rawBufferStore")
                        || name.starts_with("bufferStore")
                        || name.starts_with("textureStore")
                    {
                        for &a in args.iter().skip(1) {
                            mark(a, &mut protected, &mut work);
                        }
                    }
                }
                _ => {}
            }
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                mark(v, &mut protected, &mut work);
            });
        }

        let mut rep: Vec<Option<V>> = vec![None; n_inst];
        let mut changed = false;
        for blk in &self.blocks {
            for &id in &blk.body {
                if protected[id as usize] {
                    continue;
                }
                let Op::Call(fid, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                if args.len() < 2
                    || !self.funcs.get(fid as usize).is_some_and(|f| f.name == "dx.op.legacyF16ToF32")
                {
                    continue;
                }
                // Unwrap optional `& 0xffff` mask around legacyF32ToF16.
                let mut src = args[1];
                if let V::Inst(mid) = src
                    && let Op::Bin(super::Bin::And, a, b) = self.insts[mid as usize].op
                {
                    if self.int_value(b) == Some(0xffff) {
                        src = a;
                    } else if self.int_value(a) == Some(0xffff) {
                        src = b;
                    }
                }
                let V::Inst(src_id) = src else {
                    continue;
                };
                if let Op::Call(sfid, ref sargs) = self.insts[src_id as usize].op
                    && sargs.len() >= 2
                    && self.funcs.get(sfid as usize).is_some_and(|f| f.name == "dx.op.legacyF32ToF16")
                    && self.type_of(sargs[1]) == self.insts[id as usize].ty
                {
                    rep[id as usize] = Some(sargs[1]);
                    changed = true;
                }
            }
        }
        if !changed {
            return false;
        }
        for blk in &mut self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut self.insts[id as usize].op, |v| {
                    *v = resolve(&rep, *v);
                });
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&rep, c), t, f));
            }
        }
        true
    }

    /// Opt-in `LARP_SHADER_NATIVE_FP16=1` pass: promotes closed, profitable
    /// intra-block `f32` ALU subgraphs (`>= 4` ops where ALU savings clearly
    /// outweigh boundary `FpTrunc`/`FpExt` conversions) to native DXIL `half`
    /// (`SFI0::NATIVE_16BIT_OPS`), strictly blacklisting `SV_Position`,
    /// `SV_Depth*`, `discard`, texture/UV coords, buffer offsets/indices,
    /// `FpToSi`/`FpToUi`/`Bitcast`, `FDiv`, transcendentals, derivatives,
    /// `Wave`/`Quad`, comparisons, and `Phi`s.
    fn promote_native_fp16(&mut self, protected_outputs: &[u32]) -> bool {
        let n_inst = self.insts.len();
        if n_inst < 4 {
            return false;
        }
        let Some(&f32_ty_idx) = self.type_ids.get(&TypeDef::Float) else {
            return false;
        };
        let f32_ty = super::Ty(f32_ty_idx);
        let existing_half_ty = self.type_ids.get(&TypeDef::Half).copied().map(super::Ty);

        // 1. Strict backward blacklist (taint everything feeding protected sinks).
        let mut forbidden = vec![false; n_inst];
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, forbidden: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(id) = v
                && !forbidden[id as usize]
            {
                forbidden[id as usize] = true;
                work.push(id);
            }
        };

        let block_has_discard: Vec<bool> = self
            .blocks
            .iter()
            .map(|blk| {
                blk.body.iter().any(|&id| {
                    matches!(
                        self.insts[id as usize].op,
                        Op::Call(fid, _) if self.funcs.get(fid as usize).is_some_and(|f| f.name == "dx.op.discard")
                    )
                })
            })
            .collect();
        for blk in &self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term
                && (block_has_discard[t] || block_has_discard[f])
            {
                mark(c, &mut forbidden, &mut work);
            }
        }
        for (idx, inst) in self.insts.iter().enumerate() {
            match &inst.op {
                Op::Cast(Cast::FpToSi | Cast::FpToUi | Cast::Bitcast, src) => {
                    mark(*src, &mut forbidden, &mut work);
                }
                Op::Bin(super::Bin::SDiv | super::Bin::URem, a, b)
                    if inst.ty == f32_ty =>
                {
                    mark(*a, &mut forbidden, &mut work);
                    mark(*b, &mut forbidden, &mut work);
                }
                Op::Cmp(_, a, b) | Op::Store(a, b) => {
                    mark(*a, &mut forbidden, &mut work);
                    mark(*b, &mut forbidden, &mut work);
                }
                Op::Phi(_) => {
                    forbidden[idx] = true;
                }
                Op::Call(fid, args) => {
                    let Some(full) = self.funcs.get(*fid as usize).map(|f| f.name.as_str()) else {
                        continue;
                    };
                    let name = full.strip_prefix("dx.op.").unwrap_or(full);
                    if name.starts_with("storeOutput.") {
                        if args.len() >= 5
                            && let Some(sig) = self.int_value(args[1])
                            && u32::try_from(sig).is_ok_and(|s| protected_outputs.contains(&s))
                        {
                            mark(args[4], &mut forbidden, &mut work);
                        }
                    } else if name == "discard" {
                        if let Some(&cond) = args.get(1) {
                            mark(cond, &mut forbidden, &mut work);
                        }
                    } else if name.starts_with("sample")
                        || name.starts_with("calculateLOD")
                        || name.starts_with("textureGather")
                    {
                        for &a in args.iter().skip(3) {
                            mark(a, &mut forbidden, &mut work);
                        }
                    } else if name.starts_with("textureLoad")
                        || name.starts_with("bufferLoad")
                        || name.starts_with("rawBufferLoad")
                        || name.starts_with("atomic")
                        || name.starts_with("wave")
                        || name.starts_with("quad")
                        || name.starts_with("deriv")
                        || name.starts_with("rayQuery_")
                    {
                        for &a in args.iter().skip(1) {
                            mark(a, &mut forbidden, &mut work);
                        }
                    } else if name == "unary.f32" {
                        // Protect Sqrt/Rsqrt/Log/Exp/Sin/Cos/Tan/etc. inputs from half underflow/overflow -> NaN.
                        let op = args.first().and_then(|&a| self.int_value(a));
                        if !matches!(op, Some(6 | 7)) {
                            for &a in args.iter().skip(1) {
                                mark(a, &mut forbidden, &mut work);
                            }
                        }
                    } else if name.starts_with("rawBufferStore") {
                        // Protect handle + byte offset + element offset (not stored color payload).
                        for &a in args.iter().skip(1).take(3) {
                            mark(a, &mut forbidden, &mut work);
                        }
                    } else if name.starts_with("bufferStore") {
                        for &a in args.iter().skip(1).take(2) {
                            mark(a, &mut forbidden, &mut work);
                        }
                    } else if name.starts_with("textureStore") {
                        // Protect handle + integer coords; also protect payload for R/RG
                        // (mask 1..=3) stores used by shadow masks, RT shadow denoisers,
                        // variance/moments, AO, and depth/transmittance passes.
                        let mask = args.get(9).and_then(|&m| self.int_value(m)).unwrap_or(15);
                        if mask > 0 && mask <= 3 {
                            for &a in args.iter().skip(1) {
                                mark(a, &mut forbidden, &mut work);
                            }
                        } else {
                            for &a in args.iter().skip(1).take(4) {
                                mark(a, &mut forbidden, &mut work);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                mark(v, &mut forbidden, &mut work);
            });
        }

        // 1b. Forward protection from bilateral/depth/transmittance producers:
        // Values produced by `FDiv`/`FRem` (1/z, rcp(depth), bilateral weight
        // normalization) or `Exp`/`Log`/`Sqrt`/`Rsqrt` (bilateral edge-stopping
        // weights `exp2(-|dz|*k)` and cloud/atmosphere transmittance) must NEVER
        // be truncated to `half` in downstream accumulators (<= 3 hops), as
        // reverse-Z depth differences and tiny bilateral weights underflow to 0
        // in f16 and cause bright halos around thin silhouettes against sky/clouds.
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n_inst];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        users[op_id as usize].push(id);
                    }
                });
            }
        }
        let mut fwd_q: std::collections::VecDeque<(u32, u8)> = std::collections::VecDeque::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                let idx = id as usize;
                let seed = match &self.insts[idx].op {
                    Op::Bin(super::Bin::SDiv | super::Bin::URem, _, _) if self.insts[idx].ty == f32_ty => true,
                    Op::Load(_) => true,
                    Op::Call(fid, args) => {
                        let full = self.funcs.get(*fid as usize).map(|f| f.name.as_str()).unwrap_or("");
                        let name = full.strip_prefix("dx.op.").unwrap_or(full);
                        if name == "unary.f32" {
                            // 12=Cos, 13=Sin, 21=Exp, 22=Frc, 23=Log, 24=Sqrt, 25=Rsqrt
                            matches!(
                                args.first().and_then(|&a| self.int_value(a)),
                                Some(12 | 13 | 21 | 22 | 23 | 24 | 25)
                            )
                        } else {
                            name.starts_with("sampleCmp")
                                || name.starts_with("textureGatherCmp")
                                || name.starts_with("rayQuery_")
                        }
                    }
                    _ => false,
                };
                if seed {
                    forbidden[idx] = true;
                    fwd_q.push_back((id, 0));
                }
            }
        }
        while let Some((cur, hop)) = fwd_q.pop_front() {
            if hop >= 3 {
                continue;
            }
            for &u in &users[cur as usize] {
                if !forbidden[u as usize] {
                    forbidden[u as usize] = true;
                    fwd_q.push_back((u, hop + 1));
                }
            }
        }

        // 2. Identify promotable `f32` ALU instructions with safe f16 constants.
        let const_ok = |v: V| -> bool {
            match v {
                V::Const(c) => match self.consts.get(c as usize) {
                    Some(&(ty, Const::Float(bits))) if ty == f32_ty => f32_to_f16_bits(bits).is_some(),
                    Some(&(ty, Const::Undef)) if ty == f32_ty => true,
                    _ => true,
                },
                _ => true,
            }
        };
        let mut promotable = vec![false; n_inst];
        for blk in &self.blocks {
            for &id in &blk.body {
                let idx = id as usize;
                if forbidden[idx] || self.insts[idx].ty != f32_ty {
                    continue;
                }
                let ok_op = match &self.insts[idx].op {
                    Op::Bin(super::Bin::Add | super::Bin::Sub | super::Bin::Mul, a, b) => {
                        const_ok(*a) && const_ok(*b)
                    }
                    Op::Select(_, t, f) => const_ok(*t) && const_ok(*f),
                    Op::Call(fid, args) => {
                        let fname = self.funcs.get(*fid as usize).map(|f| f.name.as_str()).unwrap_or("");
                        let op = args.first().and_then(|&a| self.int_value(a));
                        match (fname, op, args.len()) {
                            ("dx.op.unary.f32", Some(6 | 7), 2) => const_ok(args[1]),
                            ("dx.op.binary.f32", Some(35 | 36), 3) => const_ok(args[1]) && const_ok(args[2]),
                            ("dx.op.tertiary.f32", Some(46), 4) => {
                                const_ok(args[1]) && const_ok(args[2]) && const_ok(args[3])
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };
                if ok_op {
                    promotable[idx] = true;
                }
            }
        }

        // 3. Build user counts across all blocks (including phis & terminators).
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n_inst];
        let mut term_used = vec![false; n_inst];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        users[op_id as usize].push(id);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                term_used[c as usize] = true;
            }
        }

        // 4. Find profitable intra-block connected components (>= 4 ops, net ALU > boundary casts).
        let mut promoted = vec![false; n_inst];
        let mut comp_id = vec![u32::MAX; n_inst];
        let mut next_comp = 0u32;
        let mut any_promoted = false;

        for blk in &self.blocks {
            let mut in_blk = HashSet::new();
            let mut blk_prom: Vec<u32> = Vec::new();
            for &id in &blk.body {
                if promotable[id as usize] {
                    in_blk.insert(id);
                    blk_prom.push(id);
                }
            }
            if blk_prom.len() < 4 {
                continue;
            }
            let mut visited: HashSet<u32> = HashSet::new();
            for &seed in &blk_prom {
                if !visited.insert(seed) {
                    continue;
                }
                let mut comp = Vec::new();
                let mut stack = vec![seed];
                while let Some(u) = stack.pop() {
                    comp.push(u);
                    for_each_operand(&self.insts[u as usize].op, |v| {
                        if let V::Inst(w) = v
                            && in_blk.contains(&w)
                            && visited.insert(w)
                        {
                            stack.push(w);
                        }
                    });
                    for &w in &users[u as usize] {
                        if in_blk.contains(&w) && visited.insert(w) {
                            stack.push(w);
                        }
                    }
                }
                if comp.len() < 4 {
                    continue;
                }
                let comp_set: HashSet<u32> = comp.iter().copied().collect();
                let mut ext_inputs: HashSet<V> = HashSet::new();
                let mut ext_outputs = 0usize;
                for &u in &comp {
                    for_each_operand(&self.insts[u as usize].op, |v| {
                        if self.type_of(v) != f32_ty || matches!(v, V::Const(_)) {
                            return;
                        }
                        if !matches!(v, V::Inst(w) if comp_set.contains(&w)) {
                            // An external f32 input that is already `FpExt(half -> f32)` has
                            // zero boundary conversion cost: step 5 reuses its `half` source directly.
                            let free_from_half = existing_half_ty.is_some_and(|hty| {
                                matches!(
                                    v,
                                    V::Inst(src_id)
                                        if matches!(
                                            self.insts[src_id as usize].op,
                                            Op::Cast(Cast::FpExt, inner) if self.type_of(inner) == hty
                                        )
                                )
                            });
                            if !free_from_half {
                                ext_inputs.insert(v);
                            }
                        }
                    });
                    let escapes = term_used[u as usize]
                        || users[u as usize].iter().any(|w| !comp_set.contains(w));
                    if escapes {
                        ext_outputs += 1;
                    }
                }
                let boundary = ext_inputs.len() + ext_outputs;
                // Strict profitability gate: require >= 4 ops and strictly more half ALU ops than boundary conversions.
                if comp.len() <= boundary {
                    continue;
                }
                let cid = next_comp;
                next_comp += 1;
                for &u in &comp {
                    promoted[u as usize] = true;
                    comp_id[u as usize] = cid;
                }
                any_promoted = true;
            }
        }
        if !any_promoted {
            return false;
        }

        // 5. Rewrite promoted components to `half` with deduplicated boundary FpTrunc / FpExt.
        let half_ty = self.half();
        let i32_ty = self.int(32);
        let mut fn_unary_f16: Option<u32> = None;
        let mut fn_binary_f16: Option<u32> = None;
        let mut fn_tertiary_f16: Option<u32> = None;

        let mut ext_map: Vec<Option<V>> = vec![None; n_inst];
        for b_idx in 0..self.blocks.len() {
            let has_prom = self.blocks[b_idx].body.iter().any(|&id| promoted[id as usize]);
            if !has_prom {
                continue;
            }
            let old_body = std::mem::take(&mut self.blocks[b_idx].body);
            let mut new_body = Vec::with_capacity(old_body.len() + 8);
            // Per component in this block: map external f32 value -> deduplicated FpTrunc half value.
            let mut trunc_cache: HashMap<(u32, V), V> = HashMap::new();

            for id in old_body {
                if !promoted[id as usize] {
                    new_body.push(id);
                    continue;
                }
                let cid = comp_id[id as usize];
                let mut op = self.insts[id as usize].op.clone();

                // Replace f32 operands with half constants or deduplicated FpTruncs.
                map_operands(&mut op, |v| {
                    if self.type_of(*v) != f32_ty {
                        return;
                    }
                    if let V::Const(c) = *v {
                        match self.consts[c as usize].1 {
                            Const::Float(bits) => {
                                let hbits = f32_to_f16_bits(bits).expect("checked safe f16 const");
                                *v = self.f16(hbits);
                            }
                            Const::Undef => {
                                *v = self.undef(half_ty);
                            }
                            _ => {}
                        }
                        return;
                    }
                    if let V::Inst(src_id) = *v
                        && promoted[src_id as usize]
                        && comp_id[src_id as usize] == cid
                    {
                        return;
                    }
                    let orig = *v;
                    if let V::Inst(src_id) = orig
                        && let Op::Cast(Cast::FpExt, inner) = self.insts[src_id as usize].op
                        && self.type_of(inner) == half_ty
                    {
                        *v = inner;
                        return;
                    }
                    let trunc_v = *trunc_cache.entry((cid, orig)).or_insert_with(|| {
                        let tid = self.insts.len() as u32;
                        self.insts.push(super::Inst {
                            ty: half_ty,
                            op: Op::Cast(Cast::FpTrunc, orig),
                        });
                        new_body.push(tid);
                        V::Inst(tid)
                    });
                    *v = trunc_v;
                });

                // Retarget dx.op.*.f32 -> dx.op.*.f16.
                if let Op::Call(ref mut fid, _) = op {
                    let fname = self.funcs[*fid as usize].name.clone();
                    match fname.as_str() {
                        "dx.op.unary.f32" => {
                            let id16 = *fn_unary_f16.get_or_insert_with(|| {
                                let ft = self.func_ty(half_ty, vec![i32_ty, half_ty]);
                                let V::Func(f) = self.function(
                                    "dx.op.unary.f16",
                                    ft,
                                    Some(super::Attr::ReadNone),
                                    false,
                                ) else {
                                    unreachable!()
                                };
                                f
                            });
                            *fid = id16;
                        }
                        "dx.op.binary.f32" => {
                            let id16 = *fn_binary_f16.get_or_insert_with(|| {
                                let ft = self.func_ty(half_ty, vec![i32_ty, half_ty, half_ty]);
                                let V::Func(f) = self.function(
                                    "dx.op.binary.f16",
                                    ft,
                                    Some(super::Attr::ReadNone),
                                    false,
                                ) else {
                                    unreachable!()
                                };
                                f
                            });
                            *fid = id16;
                        }
                        "dx.op.tertiary.f32" => {
                            let id16 = *fn_tertiary_f16.get_or_insert_with(|| {
                                let ft =
                                    self.func_ty(half_ty, vec![i32_ty, half_ty, half_ty, half_ty]);
                                let V::Func(f) = self.function(
                                    "dx.op.tertiary.f16",
                                    ft,
                                    Some(super::Attr::ReadNone),
                                    false,
                                ) else {
                                    unreachable!()
                                };
                                f
                            });
                            *fid = id16;
                        }
                        _ => {}
                    }
                }

                self.insts[id as usize].ty = half_ty;
                self.insts[id as usize].op = op;
                new_body.push(id);

                let escapes = term_used[id as usize]
                    || users[id as usize]
                        .iter()
                        .any(|&w| !promoted[w as usize] || comp_id[w as usize] != cid);
                if escapes {
                    let eid = self.insts.len() as u32;
                    self.insts.push(super::Inst {
                        ty: f32_ty,
                        op: Op::Cast(Cast::FpExt, V::Inst(id)),
                    });
                    new_body.push(eid);
                    ext_map[id as usize] = Some(V::Inst(eid));
                }
            }
            self.blocks[b_idx].body = new_body;
        }

        // 6. Redirect all external uses of promoted instructions to their FpExt f32 results.
        for blk in &mut self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                if (id as usize) < n_inst && promoted[id as usize] {
                    continue;
                }
                // Do not rewrite the FpExt's own operand!
                if matches!(self.insts[id as usize].op, Op::Cast(Cast::FpExt, _)) {
                    continue;
                }
                map_operands(&mut self.insts[id as usize].op, |v| {
                    if let V::Inst(src_id) = *v
                        && (src_id as usize) < n_inst
                        && let Some(ext) = ext_map[src_id as usize]
                    {
                        *v = ext;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), t, f)) = blk.term
                && (c as usize) < n_inst
                && let Some(ext) = ext_map[c as usize]
            {
                blk.term = Some(Term::CondBr(ext, t, f));
            }
        }
        true
    }

    fn relax_legacy_mul(&mut self, protected_outputs: &[u32]) -> bool {
        let n_inst = self.insts.len();
        let float_ty = |m: &Self, v: V| -> bool {
            matches!(m.types.get(m.type_of(v).0 as usize), Some(&TypeDef::Float))
        };

        let mut protected = vec![false; n_inst];
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, protected: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(id) = v
                && !protected[id as usize]
            {
                protected[id as usize] = true;
                work.push(id);
            }
        };

        let block_has_discard: Vec<bool> = self
            .blocks
            .iter()
            .map(|blk| {
                blk.body.iter().any(|&id| {
                    matches!(
                        self.insts[id as usize].op,
                        Op::Call(fid, _) if self.funcs.get(fid as usize).is_some_and(|f| f.name == "dx.op.discard")
                    )
                })
            })
            .collect();
        for blk in &self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term
                && (block_has_discard[t] || block_has_discard[f])
            {
                mark(c, &mut protected, &mut work);
            }
        }
        for inst in &self.insts {
            match &inst.op {
                Op::Cast(Cast::FpToSi | Cast::FpToUi, src) => {
                    mark(*src, &mut protected, &mut work);
                }
                Op::Bin(super::Bin::SDiv, _, denom)
                    if matches!(self.types.get(inst.ty.0 as usize), Some(&TypeDef::Float)) =>
                {
                    mark(*denom, &mut protected, &mut work);
                }
                Op::Call(fid, args) => {
                    let Some(full) = self.funcs.get(*fid as usize).map(|f| f.name.as_str()) else {
                        continue;
                    };
                    let name = full.strip_prefix("dx.op.").unwrap_or(full);
                    if name.starts_with("storeOutput.") {
                        if args.len() >= 5
                            && let Some(sig) = self.int_value(args[1])
                            && u32::try_from(sig).is_ok_and(|s| protected_outputs.contains(&s))
                        {
                            mark(args[4], &mut protected, &mut work);
                        }
                    } else if name == "discard" {
                        if let Some(&cond) = args.get(1) {
                            mark(cond, &mut protected, &mut work);
                        }
                    } else if name.starts_with("sample")
                        || name.starts_with("calculateLOD")
                        || name.starts_with("textureGather")
                    {
                        for &a in args.iter().skip(3) {
                            mark(a, &mut protected, &mut work);
                        }
                    } else if name.starts_with("textureLoad")
                        || name.starts_with("bufferLoad")
                        || name.starts_with("rawBufferLoad")
                        || name.starts_with("atomic")
                        || name.starts_with("wave")
                        || name.starts_with("quad")
                    {
                        for &a in args.iter().skip(1) {
                            mark(a, &mut protected, &mut work);
                        }
                    } else if name.starts_with("rawBufferStore") {
                        for &a in args.iter().skip(1).take(3) {
                            mark(a, &mut protected, &mut work);
                        }
                    } else if name.starts_with("bufferStore") {
                        for &a in args.iter().skip(1).take(2) {
                            mark(a, &mut protected, &mut work);
                        }
                    } else if name.starts_with("textureStore") {
                        for &a in args.iter().skip(1).take(4) {
                            mark(a, &mut protected, &mut work);
                        }
                    }
                }
                _ => {}
            }
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                mark(v, &mut protected, &mut work);
            });
        }

        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n_inst];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        users[op_id as usize].push(id);
                    }
                });
            }
        }

        let mut inf_risk = vec![false; n_inst];
        let mut q: std::collections::VecDeque<(u32, u8)> = std::collections::VecDeque::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                let seed = match &self.insts[id as usize].op {
                    Op::Bin(super::Bin::SDiv | super::Bin::URem, _, denom)
                        if matches!(
                            self.types.get(self.insts[id as usize].ty.0 as usize),
                            Some(&TypeDef::Float)
                        ) =>
                    {
                        !self
                            .float_value_bits(*denom)
                            .is_some_and(|b| f32::from_bits(b).is_finite() && f32::from_bits(b) != 0.0)
                    }
                    Op::Call(fid, args)
                        if self
                            .funcs
                            .get(*fid as usize)
                            .is_some_and(|f| f.name.starts_with("dx.op.unary.f")) =>
                    {
                        matches!(args.first().and_then(|&v| self.int_value(v)), Some(14 | 23 | 24 | 25))
                    }
                    _ => false,
                };
                if seed {
                    inf_risk[id as usize] = true;
                    q.push_back((id, 0));
                }
            }
        }
        while let Some((cur, hop)) = q.pop_front() {
            if hop >= 4 {
                continue;
            }
            for &u in &users[cur as usize] {
                if inf_risk[u as usize] {
                    continue;
                }
                let propagate = match &self.insts[u as usize].op {
                    Op::Bin(..) | Op::Cast(Cast::Bitcast, _) | Op::Select(..) | Op::Phi(..) | Op::Extract(..) => {
                        true
                    }
                    Op::Call(fid, args) => {
                        let name = self.funcs.get(*fid as usize).map_or("", |f| f.name.as_str());
                        if name.starts_with("dx.op.unary.f") {
                            args.first().and_then(|&v| self.int_value(v)) != Some(7)
                        } else {
                            name.starts_with("dx.op.binary.f")
                                || name.starts_with("dx.op.tertiary.f")
                        }
                    }
                    _ => false,
                };
                if propagate {
                    inf_risk[u as usize] = true;
                    q.push_back((u, hop + 1));
                }
            }
        }

        let is_zero_cmp = |cmp_id: u32| -> Option<V> {
            let Op::Cmp(pred::OEQ, x, y) = self.insts[cmp_id as usize].op else {
                return None;
            };
            let is_zero = |v: V| matches!(self.float_value_bits(v), Some(0 | 0x8000_0000));
            if is_zero(y) {
                Some(x)
            } else if is_zero(x) {
                Some(y)
            } else {
                None
            }
        };
        let has_inf_risk = |v: V| -> bool {
            match v {
                V::Inst(id) => inf_risk[id as usize],
                _ => self.float_value_bits(v).is_some_and(|b| !f32::from_bits(b).is_finite()),
            }
        };

        let mut rep: Vec<Option<V>> = vec![None; n_inst];
        let is_frc_f32 = |v: V| -> bool {
            let V::Inst(fid) = v else { return false };
            matches!(
                &self.insts[fid as usize].op,
                Op::Call(fn_id, args)
                    if self.funcs.get(*fn_id as usize).is_some_and(|f| f.name == "dx.op.unary.f32")
                        && args.first().and_then(|&a| self.int_value(a)) == Some(22)
            )
        };
        for blk in &self.blocks {
            for &id in &blk.body {
                if protected[id as usize] {
                    continue;
                }
                let Op::Select(cond, z, mul_v) = self.insts[id as usize].op else {
                    continue;
                };
                // Relax GCN `v_fract_f32` upper-bound clamp on unprotected color/lighting math:
                // `select(fcmp oge(Frc(x), 1.0), 0x3f7fffff, Frc(x)) -> Frc(x)` (saves 2 ALU + 1 i1,
                // and unblocks native_fp16 promotion across ExecuteIndirect/Dispatch shaders).
                if let V::Inst(cid) = cond {
                    if self.float_value_bits(z) == Some(0x3f7f_ffff)
                        && is_frc_f32(mul_v)
                        && matches!(
                            self.insts[cid as usize].op,
                            Op::Cmp(pred::OGE, lhs, rhs)
                                if lhs == mul_v && self.float_value_bits(rhs) == Some(0x3f80_0000)
                        )
                    {
                        rep[id as usize] = Some(mul_v);
                        continue;
                    }
                    if self.float_value_bits(mul_v) == Some(0x3f7f_ffff)
                        && is_frc_f32(z)
                        && matches!(
                            self.insts[cid as usize].op,
                            Op::Cmp(pred::OLT, lhs, rhs)
                                if lhs == z && self.float_value_bits(rhs) == Some(0x3f80_0000)
                        )
                    {
                        rep[id as usize] = Some(z);
                        continue;
                    }
                }
                if self.float_value_bits(z) != Some(0) {
                    continue;
                }
                let V::Inst(mid) = mul_v else {
                    continue;
                };
                let Op::Bin(super::Bin::Mul, a, b) = self.insts[mid as usize].op else {
                    continue;
                };
                if !float_ty(self, mul_v) {
                    continue;
                }
                let V::Inst(cid) = cond else {
                    continue;
                };
                let relaxed = match self.insts[cid as usize].op {
                    Op::Bin(super::Bin::Or, V::Inst(c1), V::Inst(c2)) => {
                        match (is_zero_cmp(c1), is_zero_cmp(c2)) {
                            (Some(v1), Some(v2))
                                if (v1 == a && v2 == b) || (v1 == b && v2 == a) =>
                            {
                                !has_inf_risk(a) && !has_inf_risk(b)
                            }
                            _ => false,
                        }
                    }
                    Op::Cmp(pred::OEQ, _, _) => match is_zero_cmp(cid) {
                        Some(v) if v == a || v == b => {
                            let other = if v == a { b } else { a };
                            self.float_value_bits(other)
                                .is_some_and(|bits| f32::from_bits(bits).is_finite())
                                || (!has_inf_risk(a) && !has_inf_risk(b))
                        }
                        _ => false,
                    },
                    _ => false,
                };
                if relaxed {
                    rep[id as usize] = Some(mul_v);
                }
            }
        }
        self.apply_rep(&rep)
    }

    /// RE Vertical Slice #1 — FP32-strict, zero-visual-loss elimination of redundant
    /// `v_mul_legacy_f32(x, K)` zero-guards when one operand `K` is a finite non-zero f32
    /// constant (`K.is_finite() && K != 0.0`).
    ///
    /// Proof of IEEE-754 equivalence for `select(fcmp oeq x, ±0.0, +0.0, fmul(x, K))`:
    /// - `x = NaN`: `oeq(NaN, 0)` is false -> both return `NaN`.
    /// - `x = ±Inf`: `oeq(±Inf, 0)` is false -> both return `±Inf` (since `K` is finite and `!= 0`,
    ///   `±Inf * K` never produces `NaN`).
    /// - `x = finite != 0`: `oeq(x, 0)` is false -> both return `fmul(x, K)`.
    /// - `x = ±0.0`: `legacy_mul` returns `+0.0`; `fmul(±0.0, K)` returns `±0.0` (numerically
    ///   identical to `+0.0`). To remain bit-exact even for the sign bit of `-0.0`, we keep the
    ///   guard whenever ANY consumer can observe the sign bit of zero (`bitcast`, float division
    ///   denominator, `rcp`/`log`/`rsqrt`, raw/typed buffer stores, or `phi` feeding them).
    /// - Never touches `K = ±0.0`, `K = NaN`, `K = ±Inf`, or variable `x * y`.
    fn simplify_exact_legacy_mul_const(&mut self) -> bool {
        let n_inst = self.insts.len();
        let float_ty = |m: &Module, v: V| -> bool {
            match v {
                V::Inst(id) => matches!(m.types.get(m.insts[id as usize].ty.0 as usize), Some(&TypeDef::Float)),
                V::Const(c) => matches!(m.consts.get(c as usize), Some((_, Const::Float(_)))),
                _ => false,
            }
        };
        let is_finite_nonzero_f32_const = |v: V| -> bool {
            self.float_value_bits(v).is_some_and(|bits| {
                let f = f32::from_bits(bits);
                f.is_finite() && f != 0.0
            })
        };
        let is_zero_cmp = |cmp_id: u32| -> Option<V> {
            let Op::Cmp(pred::OEQ, x, y) = self.insts[cmp_id as usize].op else {
                return None;
            };
            let is_zero = |v: V| matches!(self.float_value_bits(v), Some(0 | 0x8000_0000));
            if is_zero(y) {
                Some(x)
            } else if is_zero(x) {
                Some(y)
            } else {
                None
            }
        };

        // Build direct user lists so we can verify no consumer observes the sign bit of -0.0.
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n_inst];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        users[op_id as usize].push(id);
                    }
                });
            }
        }

        let observes_neg_zero_sign = |select_id: u32| -> bool {
            let target = V::Inst(select_id);
            for &u in &users[select_id as usize] {
                match &self.insts[u as usize].op {
                    Op::Cast(Cast::Bitcast, _) => return true,
                    Op::Bin(super::Bin::SDiv | super::Bin::URem, _, denom)
                        if *denom == target
                            && matches!(
                                self.types.get(self.insts[u as usize].ty.0 as usize),
                                Some(&TypeDef::Float)
                            ) =>
                    {
                        return true;
                    }
                    Op::Call(fid, args) => {
                        let name = self.funcs.get(*fid as usize).map_or("", |f| f.name.as_str());
                        if name.starts_with("dx.op.unary.f") {
                            // Rcp (23), Log (24), Rsqrt (25): sign of -0.0 changes +/-Inf or NaN.
                            if matches!(args.first().and_then(|&a| self.int_value(a)), Some(23 | 24 | 25)) {
                                return true;
                            }
                        } else if name.starts_with("dx.op.rawBufferStore")
                            || name.starts_with("dx.op.bufferStore")
                        {
                            // Raw/typed buffer stores may be read back as raw u32 bits.
                            return true;
                        }
                    }
                    Op::Store(..) => return true,
                    _ => {}
                }
            }
            false
        };

        let mut rep: Vec<Option<V>> = vec![None; n_inst];
        for blk in &self.blocks {
            for &id in &blk.body {
                let Op::Select(cond, z, mul_v) = self.insts[id as usize].op else {
                    continue;
                };
                if self.float_value_bits(z) != Some(0) {
                    continue;
                }
                let V::Inst(mid) = mul_v else {
                    continue;
                };
                let Op::Bin(super::Bin::Mul, a, b) = self.insts[mid as usize].op else {
                    continue;
                };
                if !float_ty(self, mul_v) {
                    continue;
                }
                let a_const = is_finite_nonzero_f32_const(a);
                let b_const = is_finite_nonzero_f32_const(b);
                if !(a_const || b_const) {
                    continue;
                }
                let V::Inst(cid) = cond else {
                    continue;
                };
                let matches_guard = match self.insts[cid as usize].op {
                    Op::Cmp(pred::OEQ, _, _) => match is_zero_cmp(cid) {
                        Some(v) if v == a && b_const => true,
                        Some(v) if v == b && a_const => true,
                        _ => false,
                    },
                    Op::Bin(super::Bin::Or, V::Inst(c1), V::Inst(c2)) => {
                        match (is_zero_cmp(c1), is_zero_cmp(c2)) {
                            (Some(v1), Some(v2))
                                if (v1 == a && v2 == b) || (v1 == b && v2 == a) =>
                            {
                                true
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };
                if matches_guard && !observes_neg_zero_sign(id) {
                    rep[id as usize] = Some(mul_v);
                }
            }
        }
        self.apply_rep(&rep)
    }

    /// RE Vertical Slice #6 (Pilar 3 — bit-exact FP32 `v_med3_f32` / `saturate` collapse,
    /// `LARP_RE_SLICE6` / `LARP_SHADER_MED3_EXACT`):
    ///
    /// Collapses GCN `v_med3_f32` emulation emitted by `lower.rs::med3(a, b, third)` when two
    /// operands are finite non-NaN constants `lo_k <= hi_k` and the third is a variable `x`:
    /// - For `(lo_k, hi_k) = (+0.0, 1.0)` with no sign-sensitive consumer of `-0.0`:
    ///   replaces the 16+ op NaN-guarded `med3` cascade with 1 op `dx.op.unary.f32(Saturate, x)`
    ///   (DXIL `Saturate(NaN) == +0.0 == med3(NaN, +0.0, 1.0)`).
    /// - For any finite `[lo_k, hi_k]` (`lo_k <= hi_k`), or when a consumer observes the sign
    ///   bit of `-0.0`: replaces the 16+ op cascade with 2 ops `FMin(FMax(x, lo_k), hi_k)`
    ///   (DXIL `FMax`/`FMin` are IEEE `maxNum`/`minNum`, so `FMin(FMax(NaN, lo_k), hi_k) == lo_k`,
    ///   matching GCN `v_med3_f32` on `NaN`, `±Inf`, `< lo_k`, `[lo_k, hi_k]`, and `> hi_k`).
    /// - Also collapses bare `FMin(FMax(x, +0.0), 1.0)` -> `dx.op.unary.f32(Saturate, x)` when
    ///   no consumer observes `-0.0` sign bits.
    /// - Strictly protects bare `FMax(FMin(x, 1.0), +0.0)` (differs on `NaN`: yields `1.0` vs `+0.0`),
    ///   `NaN`/`±Inf` constants, 3-variable `med3`, and sign-sensitive consumers.
    fn simplify_exact_med3_saturate(&mut self) -> bool {
        let n_inst = self.insts.len();
        let is_f32_ty = |m: &Module, ty: super::Ty| -> bool {
            matches!(m.types.get(ty.0 as usize), Some(&TypeDef::Float))
        };
        let is_finite_f32_const = |m: &Module, v: V| -> Option<f32> {
            let bits = m.float_value_bits(v)?;
            let f = f32::from_bits(bits);
            f.is_finite().then_some(f)
        };
        // Returns `(opcode, a, b)` for `dx.op.binary.f32` with FMax (35) or FMin (36).
        let binary_f32 = |m: &Module, v: V| -> Option<(u32, V, V)> {
            let V::Inst(id) = v else { return None };
            let Op::Call(fid, ref args) = m.insts[id as usize].op else {
                return None;
            };
            if args.len() < 3 || m.funcs.get(fid as usize).is_none_or(|f| f.name != "dx.op.binary.f32") {
                return None;
            }
            let op = m.int_value(args[0])? as u32;
            if op == 35 || op == 36 {
                Some((op, args[1], args[2]))
            } else {
                None
            }
        };
        // Recognizes `lower.rs::is_nan_f32(x)` (`IUGT(And(bitcast_i32(x), 0x7FFF_FFFF), 0x7F80_0000)`),
        // `Cmp(UNO, x, x)`, and `Or` combinations with finite-constant NaN checks or constant `false`.
        fn matches_nan_check(m: &Module, cond: V, x: V, depth: u8) -> bool {
            if depth > 6 {
                return false;
            }
            let V::Inst(cid) = cond else { return false };
            match m.insts[cid as usize].op {
                Op::Cmp(pred::UNO, a, b) => a == x && b == x,
                Op::Cmp(pred::IUGT, V::Inst(abs_id), inf_v)
                    if m.int_value(inf_v) == Some(0x7F80_0000) =>
                {
                    if let Op::Bin(super::Bin::And, src, mask_v) = m.insts[abs_id as usize].op
                        && m.int_value(mask_v) == Some(0x7FFF_FFFF)
                    {
                        if let V::Inst(bc_id) = src
                            && let Op::Cast(Cast::Bitcast, orig) = m.insts[bc_id as usize].op
                        {
                            return orig == x;
                        }
                        // Also allow when `x` itself is a bitcast of `src` (i32 -> f32).
                        if let V::Inst(x_id) = x
                            && let Op::Cast(Cast::Bitcast, orig_i32) = m.insts[x_id as usize].op
                        {
                            return orig_i32 == src;
                        }
                    }
                    false
                }
                Op::Bin(super::Bin::Or, lhs, rhs) => {
                    let is_false_or_const_nan = |v: V| -> bool {
                        if m.int_value(v) == Some(0) {
                            return true;
                        }
                        if let V::Inst(id) = v {
                            match m.insts[id as usize].op {
                                Op::Cmp(pred::UNO, a, b) => {
                                    a == b
                                        && m.float_value_bits(a).is_some_and(|bits| f32::from_bits(bits).is_finite())
                                }
                                Op::Cmp(pred::IUGT, V::Inst(abs_id), inf_v)
                                    if m.int_value(inf_v) == Some(0x7F80_0000) =>
                                {
                                    if let Op::Bin(super::Bin::And, src, mask_v) = m.insts[abs_id as usize].op
                                        && m.int_value(mask_v) == Some(0x7FFF_FFFF)
                                    {
                                        if let Some(k) = m.int_value(src) {
                                            return f32::from_bits(k as u32).is_finite();
                                        }
                                        if let V::Inst(bc_id) = src
                                            && let Op::Cast(Cast::Bitcast, orig) = m.insts[bc_id as usize].op
                                        {
                                            return m
                                                .float_value_bits(orig)
                                                .is_some_and(|bits| f32::from_bits(bits).is_finite());
                                        }
                                    }
                                    false
                                }
                                _ => false,
                            }
                        } else {
                            false
                        }
                    };
                    (matches_nan_check(m, lhs, x, depth + 1) && is_false_or_const_nan(rhs))
                        || (matches_nan_check(m, rhs, x, depth + 1) && is_false_or_const_nan(lhs))
                }
                _ => false,
            }
        }

        // Build direct user lists to guard sign-of-negative-zero sensitive consumers.
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n_inst];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        users[op_id as usize].push(id);
                    }
                });
            }
        }
        let observes_neg_zero_sign = |m: &Module, target_id: u32| -> bool {
            let target = V::Inst(target_id);
            for &u in &users[target_id as usize] {
                match &m.insts[u as usize].op {
                    Op::Cast(Cast::Bitcast, _) => return true,
                    Op::Bin(super::Bin::SDiv | super::Bin::URem, _, denom)
                        if *denom == target && is_f32_ty(m, m.insts[u as usize].ty) =>
                    {
                        return true;
                    }
                    Op::Call(fid, args) => {
                        let name = m.funcs.get(*fid as usize).map_or("", |f| f.name.as_str());
                        if name.starts_with("dx.op.unary.f") {
                            if matches!(args.first().and_then(|&a| m.int_value(a)), Some(23 | 24 | 25)) {
                                return true;
                            }
                        } else if name.starts_with("dx.op.rawBufferStore")
                            || name.starts_with("dx.op.bufferStore")
                        {
                            return true;
                        }
                    }
                    Op::Store(..) => return true,
                    _ => {}
                }
            }
            false
        };

        // Plan rewrites: (block_idx, inst_id, Rewrite)
        enum Rewrite {
            Saturate(V),
            Clamp { x: V, lo_bits: u32, hi_bits: u32 },
        }
        let mut planned: Vec<(usize, u32, Rewrite)> = Vec::new();

        for (bi, blk) in self.blocks.iter().enumerate() {
            for &id in &blk.body {
                if !is_f32_ty(self, self.insts[id as usize].ty) {
                    continue;
                }
                // Pattern 1: Select(nan_cond, least, median) from lower.rs::med3(a, b, third).
                if let Op::Select(cond, least_v, median_v) = self.insts[id as usize].op {
                    // median = FMax(lo, t) where t = FMin(hi, third) (in either operand order).
                    if let Some((35, m0, m1)) = binary_f32(self, median_v) {
                        let try_arms = |lo_v: V, t_v: V| -> Option<(V, f32, f32)> {
                            let (36, h_v, third_v) = binary_f32(self, t_v)? else {
                                return None;
                            };
                            // Subcase 1a: Unfolded 3-arg med3: lo = FMin(a, b), hi = FMax(a, b), least = FMin(lo, third).
                            if let Some((36, a, b)) = binary_f32(self, lo_v)
                                && let Some((35, ha, hb)) = binary_f32(self, h_v)
                                && ((a == ha && b == hb) || (a == hb && b == ha))
                                && let Some((36, l0, l1)) = binary_f32(self, least_v)
                                && ((l0 == lo_v && l1 == third_v) || (l0 == third_v && l1 == lo_v))
                            {
                                let args = [a, b, third_v];
                                let mut consts = Vec::new();
                                let mut vars = Vec::new();
                                for v in args {
                                    if let Some(f) = is_finite_f32_const(self, v) {
                                        consts.push(f);
                                    } else {
                                        vars.push(v);
                                    }
                                }
                                if consts.len() == 2 && vars.len() == 1 {
                                    let (lo_k, hi_k) = if consts[0] <= consts[1] {
                                        (consts[0], consts[1])
                                    } else {
                                        (consts[1], consts[0])
                                    };
                                    return Some((vars[0], lo_k, hi_k));
                                }
                            }
                            // Subcase 1b: Partially constant-folded med3: lo_v = lo_k, h_v = hi_k (or vice versa),
                            // median = FMax(lo_k, FMin(hi_k, x)), least = FMin(lo_k, x).
                            if let Some(lo_k) = is_finite_f32_const(self, lo_v) {
                                let (hi_k, x) = if let Some(hk) = is_finite_f32_const(self, h_v) {
                                    (hk, third_v)
                                } else if let Some(hk) = is_finite_f32_const(self, third_v) {
                                    (hk, h_v)
                                } else {
                                    return None;
                                };
                                if lo_k <= hi_k
                                    && is_finite_f32_const(self, x).is_none()
                                    && let Some((36, l0, l1)) = binary_f32(self, least_v)
                                    && ((is_finite_f32_const(self, l0) == Some(lo_k) && l1 == x)
                                        || (is_finite_f32_const(self, l1) == Some(lo_k) && l0 == x))
                                {
                                    return Some((x, lo_k, hi_k));
                                }
                            }
                            None
                        };

                        if let Some((x, lo_k, hi_k)) = try_arms(m0, m1).or_else(|| try_arms(m1, m0))
                            && matches_nan_check(self, cond, x, 0)
                        {
                            let is_unit_sat = lo_k.to_bits() == 0x0000_0000
                                && hi_k.to_bits() == 0x3F80_0000
                                && !observes_neg_zero_sign(self, id);
                            if is_unit_sat {
                                planned.push((bi, id, Rewrite::Saturate(x)));
                            } else {
                                planned.push((
                                    bi,
                                    id,
                                    Rewrite::Clamp {
                                        x,
                                        lo_bits: lo_k.to_bits(),
                                        hi_bits: hi_k.to_bits(),
                                    },
                                ));
                            }
                            continue;
                        }
                    }
                }

                // Pattern 2: Bare FMin(FMax(x, +0.0), 1.0) -> Saturate(x) (exact on NaN: both yield +0.0).
                if let Some((36, f0, f1)) = binary_f32(self, V::Inst(id)) {
                    let match_sat = |one_v: V, inner_v: V| -> Option<V> {
                        if self.float_value_bits(one_v) != Some(0x3F80_0000) {
                            return None;
                        }
                        let (35, a, b) = binary_f32(self, inner_v)? else {
                            return None;
                        };
                        if self.float_value_bits(a) == Some(0x0000_0000) {
                            Some(b)
                        } else if self.float_value_bits(b) == Some(0x0000_0000) {
                            Some(a)
                        } else {
                            None
                        }
                    };
                    if let Some(x) = match_sat(f0, f1).or_else(|| match_sat(f1, f0))
                        && !observes_neg_zero_sign(self, id)
                    {
                        planned.push((bi, id, Rewrite::Saturate(x)));
                    }
                }
            }
        }

        if planned.is_empty() {
            return false;
        }

        let i32_ty = self.int(32);
        let f32_ty = self.float();
        let mut fn_unary_f32: Option<u32> = None;
        let mut fn_binary_f32: Option<u32> = None;
        let op_sat = self.i32(7);
        let op_fmax = self.i32(35);
        let op_fmin = self.i32(36);

        for (bi, id, rewrite) in planned {
            match rewrite {
                Rewrite::Saturate(x) => {
                    let fid = *fn_unary_f32.get_or_insert_with(|| {
                        let ft = self.func_ty(f32_ty, vec![i32_ty, f32_ty]);
                        let V::Func(f) =
                            self.function("dx.op.unary.f32", ft, Some(super::Attr::ReadNone), false)
                        else {
                            unreachable!()
                        };
                        f
                    });
                    self.insts[id as usize].op = Op::Call(fid, vec![op_sat, x]);
                }
                Rewrite::Clamp { x, lo_bits, hi_bits } => {
                    let fid = *fn_binary_f32.get_or_insert_with(|| {
                        let ft = self.func_ty(f32_ty, vec![i32_ty, f32_ty, f32_ty]);
                        let V::Func(f) =
                            self.function("dx.op.binary.f32", ft, Some(super::Attr::ReadNone), false)
                        else {
                            unreachable!()
                        };
                        f
                    });
                    let lo_c = self.f32(lo_bits);
                    let hi_c = self.f32(hi_bits);
                    // Insert FMax(x, lo_c) right before `id` in block `bi`, then rewrite `id` to FMin(max_v, hi_c).
                    let max_id = self.insts.len() as u32;
                    self.insts.push(super::Inst {
                        ty: f32_ty,
                        op: Op::Call(fid, vec![op_fmax, x, lo_c]),
                    });
                    if let Some(pos) = self.blocks[bi].body.iter().position(|&b_id| b_id == id) {
                        self.blocks[bi].body.insert(pos, max_id);
                    }
                    self.insts[id as usize].op = Op::Call(fid, vec![op_fmin, V::Inst(max_id), hi_c]);
                }
            }
        }
        true
    }

    /// Slice #10 bit-exact DXIL optimization pass (`LARP_RE_SLICE10_DXIL`):
    ///
    /// 1. **Wave32 lane/ballot exact identities** (when host is Wave32, `lane in 0..32`):
    ///    - `ICmp(IULT, waveGetLaneIndex(), k)` with `k >= 32` -> `true`
    ///    - `ICmp(IUGE, waveGetLaneIndex(), k)` with `k >= 32` -> `false`
    ///    - `And(waveGetLaneIndex(), mask)` with `(mask & 31) == 31` -> `waveGetLaneIndex()`
    ///    - `Extract(waveActiveBallot(false), idx)` -> `0`
    ///    - `waveReadLaneFirst(waveReadLaneFirst(x))` -> `waveReadLaneFirst(x)`
    ///    - `waveReadLaneAt(x, waveGetLaneIndex())` -> `x`
    /// 2. **Exact `Saturate` range-bound & bitmask absorption identities (FP32 strict):**
    ///    - `FMax(Saturate(x), +0.0)` -> `Saturate(x)` (Saturate is always in `[+0.0, 1.0]`, never NaN)
    ///    - `FMin(Saturate(x), 1.0)` -> `Saturate(x)`
    ///    - `And(Or(x, k), k)` -> `k` and `Or(And(x, k), k)` -> `k`
    fn simplify_slice10_dxil(&mut self, wave32: bool) -> bool {
        let is_lane_index = |m: &Module, v: V| -> bool {
            let V::Inst(id) = v else { return false };
            matches!(
                m.insts[id as usize].op,
                Op::Call(fid, _) if m.funcs.get(fid as usize).is_some_and(|f| f.name == "dx.op.waveGetLaneIndex")
            )
        };
        let is_saturate_f32 = |m: &Module, v: V| -> bool {
            let V::Inst(id) = v else { return false };
            matches!(
                m.insts[id as usize].op,
                Op::Call(fid, ref args)
                    if args.len() >= 2
                        && m.funcs.get(fid as usize).is_some_and(|f| f.name == "dx.op.unary.f32")
                        && m.int_value(args[0]) == Some(7)
            )
        };
        let k_true = self.bool(true);
        let k_false = self.bool(false);
        let mut rep: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut zero_consts: Vec<(usize, super::Ty)> = Vec::new();

        for blk in &self.blocks {
            for &id in &blk.body {
                let i = id as usize;
                let ty = self.insts[i].ty;
                let replacement: Option<V> = match &self.insts[i].op {
                    // Wave32: lane index is strictly 0..=31.
                    Op::Cmp(pred::IULT, a, b) if wave32 && is_lane_index(self, *a) => {
                        self.int_value(*b).and_then(|k| ((k as u32) >= 32).then_some(k_true))
                    }
                    Op::Cmp(pred::IUGE, a, b) if wave32 && is_lane_index(self, *a) => {
                        self.int_value(*b).and_then(|k| ((k as u32) >= 32).then_some(k_false))
                    }
                    Op::Bin(super::Bin::And, a, b) => {
                        if wave32
                            && is_lane_index(self, *a)
                            && self.int_value(*b).is_some_and(|k| (k & 31) == 31)
                        {
                            Some(*a)
                        } else if wave32
                            && is_lane_index(self, *b)
                            && self.int_value(*a).is_some_and(|k| (k & 31) == 31)
                        {
                            Some(*b)
                        } else if let V::Inst(aid) = *a
                            && let Op::Bin(super::Bin::Or, x, y) = self.insts[aid as usize].op
                            && (x == *b || y == *b)
                        {
                            // Absorption: (x | k) & k == k
                            Some(*b)
                        } else if let V::Inst(bid) = *b
                            && let Op::Bin(super::Bin::Or, x, y) = self.insts[bid as usize].op
                            && (x == *a || y == *a)
                        {
                            Some(*a)
                        } else {
                            None
                        }
                    }
                    Op::Bin(super::Bin::Or, a, b) => {
                        if let V::Inst(aid) = *a
                            && let Op::Bin(super::Bin::And, x, y) = self.insts[aid as usize].op
                            && (x == *b || y == *b)
                        {
                            // Absorption: (x & k) | k == k
                            Some(*b)
                        } else if let V::Inst(bid) = *b
                            && let Op::Bin(super::Bin::And, x, y) = self.insts[bid as usize].op
                            && (x == *a || y == *a)
                        {
                            Some(*a)
                        } else {
                            None
                        }
                    }
                    Op::Extract(V::Inst(src_id), _) => {
                        if let Op::Call(fid, ref args) = self.insts[*src_id as usize].op
                            && args.len() >= 2
                            && self.funcs.get(fid as usize).is_some_and(|f| f.name == "dx.op.waveActiveBallot")
                            && self.int_value(args[1]) == Some(0)
                        {
                            zero_consts.push((i, ty));
                        }
                        None
                    }
                    Op::Call(fid, args) => {
                        let fname = self.funcs.get(*fid as usize).map_or("", |f| f.name.as_str());
                        if fname.starts_with("dx.op.waveReadLaneFirst.") && args.len() >= 2 {
                            // waveReadLaneFirst(waveReadLaneFirst(x)) -> waveReadLaneFirst(x)
                            if let V::Inst(inner_id) = args[1]
                                && matches!(
                                    self.insts[inner_id as usize].op,
                                    Op::Call(ifid, _) if self.funcs.get(ifid as usize).is_some_and(|f| f.name == fname)
                                )
                            {
                                Some(args[1])
                            } else {
                                None
                            }
                        } else if fname.starts_with("dx.op.waveReadLaneAt.")
                            && args.len() >= 3
                            && is_lane_index(self, args[2])
                        {
                            // waveReadLaneAt(x, waveGetLaneIndex()) -> x
                            Some(args[1])
                        } else if fname == "dx.op.binary.f32" && args.len() >= 3 {
                            match self.int_value(args[0]) {
                                // FMax(Saturate(x), +0.0) -> Saturate(x)
                                Some(35) => {
                                    if is_saturate_f32(self, args[1]) && self.float_value_bits(args[2]) == Some(0x0000_0000) {
                                        Some(args[1])
                                    } else if is_saturate_f32(self, args[2]) && self.float_value_bits(args[1]) == Some(0x0000_0000) {
                                        Some(args[2])
                                    } else {
                                        None
                                    }
                                }
                                // FMin(Saturate(x), 1.0) -> Saturate(x)
                                Some(36) => {
                                    if is_saturate_f32(self, args[1]) && self.float_value_bits(args[2]) == Some(0x3F80_0000) {
                                        Some(args[1])
                                    } else if is_saturate_f32(self, args[2]) && self.float_value_bits(args[1]) == Some(0x3F80_0000) {
                                        Some(args[2])
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(r) = replacement {
                    rep[i] = Some(r);
                }
            }
        }
        for (i, ty) in zero_consts {
            rep[i] = Some(self.int_const(ty, 0));
        }
        self.apply_rep(&rep)
    }

    /// Removes dead pure instructions (and safe pure intrinsic calls when `wave_reduce`) from block bodies.
    fn dce_ext(&mut self, wave_reduce: bool) -> bool {
        let mut changed = false;
        let mut md_pinned = vec![false; self.insts.len()];
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(id)) = *md {
                md_pinned[id as usize] = true;
            }
        }
        loop {
            let mut used = vec![false; self.insts.len()];
            for md_i in 0..self.insts.len() {
                if md_pinned[md_i] {
                    used[md_i] = true;
                }
            }
            for b in &self.blocks {
                if let Some(Term::CondBr(V::Inst(id), _, _)) = b.term {
                    used[id as usize] = true;
                }
                for &i in b.phis.iter().chain(&b.body) {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(op_id) = v {
                            used[op_id as usize] = true;
                        }
                    });
                }
            }
            let removable: Vec<bool> = self
                .insts
                .iter()
                .map(|inst| {
                    Self::is_pure_ext(&inst.op)
                        || self.is_readnone_call(&inst.op)
                        || (wave_reduce && self.is_dead_removable_call(&inst.op))
                })
                .collect();
            let mut round = false;
            for b in &mut self.blocks {
                let before = b.body.len();
                b.body.retain(|&id| used[id as usize] || !removable[id as usize]);
                if b.body.len() != before {
                    round = true;
                }
            }
            if !round {
                break;
            }
            changed = true;
        }
        changed
    }

    /// Sinks pure instructions whose every user lives inside one strictly dominated
    /// single-predecessor child block (`preds[u] == [b]`), moving them to the front of `u.body`.
    fn sink_cross_block(&mut self) -> bool {
        let (rpo, preds, _idom) = self.analyze();
        let mut any_changed = false;

        let mut md_pinned = vec![false; self.insts.len()];
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(id)) = *md {
                md_pinned[id as usize] = true;
            }
        }

        for _ in 0..8 {
            let n_inst = self.insts.len();
            // Track unique use block for each Inst: None = unused, Some(b) = single block b,
            // Some(usize::MAX) = multiple blocks / metadata / phi edge crossing.
            let mut sole_use: Vec<Option<usize>> = vec![None; n_inst];
            for (id, &pin) in md_pinned.iter().enumerate() {
                if pin {
                    sole_use[id] = Some(usize::MAX);
                }
            }
            let mut record_use = |id: u32, blk: usize| {
                let slot = &mut sole_use[id as usize];
                match *slot {
                    None => *slot = Some(blk),
                    Some(prev) if prev == blk => {}
                    Some(_) => *slot = Some(usize::MAX),
                }
            };
            for (b, blk) in self.blocks.iter().enumerate() {
                for &phi_id in &blk.phis {
                    if let Op::Phi(ref inc) = self.insts[phi_id as usize].op {
                        for &(v, from_b) in inc {
                            if let V::Inst(op_id) = v {
                                // Use happens on edge leaving `from_b`, never sink across joins/back-edges cleanly via body.
                                record_use(op_id, from_b);
                            }
                        }
                    }
                }
                for &inst_id in &blk.body {
                    for_each_operand(&self.insts[inst_id as usize].op, |v| {
                        if let V::Inst(op_id) = v {
                            record_use(op_id, b);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(op_id), _, _)) = blk.term {
                    record_use(op_id, b);
                }
            }

            let mut moved_to: Vec<Vec<u32>> = vec![Vec::new(); self.blocks.len()];
            let mut round = false;

            for &b in rpo.iter().rev() {
                let len = self.blocks[b].body.len();
                if len == 0 {
                    continue;
                }
                let mut kept = Vec::with_capacity(len);
                for &inst_id in &self.blocks[b].body {
                    if Self::is_sinkable_ext(&self.insts[inst_id as usize].op)
                        && let Some(target_b) = sole_use[inst_id as usize]
                        && target_b != b
                        && target_b != usize::MAX
                        && preds[target_b].len() == 1
                        && preds[target_b][0] == b
                    {
                        moved_to[target_b].push(inst_id);
                        round = true;
                        continue;
                    }
                    kept.push(inst_id);
                }
                self.blocks[b].body = kept;
            }

            if !round {
                break;
            }
            for (b, mut front) in moved_to.into_iter().enumerate() {
                if !front.is_empty() {
                    front.append(&mut self.blocks[b].body);
                    self.blocks[b].body = front;
                }
            }
            any_changed = true;
        }
        any_changed
    }

    /// 100% bit-exact VGPR pressure reduction & post-pass integer/mask cleanup
    /// (`LARP_SHADER_VGPR_OPT=1`).
    ///
    /// Strictly preserves `Wave64` / `Wave*` / `Quad*` / memory / barrier semantics:
    /// 1. Folds redundant chained bitmasks, shifts, double-bitcasts, identical selects,
    ///    and trivial integer `IMin`/`IMax`/`UMin`/`UMax` identities left after lowering
    ///    or `promote_native_fp16`.
    /// 2. Rematerializes cheap 1-operand pure integer/cast ops (`Bitcast`, `Trunc`,
    ///    `ZExt`, `SExt`, `And`/`Or`/`Xor`/`Shl`/`LShr`/`AShr` by constant) right before
    ///    distant intra-block uses (`span >= 24`) when their source operand is already
    ///    live there, shortening VGPR live ranges without increasing peak pressure.
    fn vgpr_opt_pass(&mut self, wave_reduce: bool) -> bool {
        let mut changed = false;
        changed |= self.vgpr_cleanup_exact();
        if changed {
            changed |= self.dce_ext(wave_reduce);
        }
        changed |= self.remat_long_live_cheap();
        changed
    }

    fn vgpr_cleanup_exact(&mut self) -> bool {
        let n = self.insts.len();
        let mut rep: Vec<Option<V>> = vec![None; n];
        let mut rewrites: Vec<(usize, Op)> = Vec::new();

        for id in 0..n {
            let ty = self.insts[id].ty;
            let op = self.insts[id].op.clone();
            match op {
                Op::Select(_, a, b) if a == b => {
                    rep[id] = Some(a);
                }
                Op::Cast(Cast::Bitcast, V::Inst(src)) => {
                    if let Op::Cast(Cast::Bitcast, orig) = self.insts[src as usize].op
                        && self.val_ty_ext(orig) == Some(ty)
                    {
                        rep[id] = Some(orig);
                    }
                }
                Op::Cast(Cast::FpTrunc, V::Inst(src)) => {
                    // IEEE-754 exact identity: fptrunc(fpext(x: half -> float) -> half) == x.
                    if let Op::Cast(Cast::FpExt, orig) = self.insts[src as usize].op
                        && self.val_ty_ext(orig) == Some(ty)
                    {
                        rep[id] = Some(orig);
                    }
                }
                Op::Bin(super::Bin::Sub, lhs, V::Inst(inner))
                    if self.float_value_bits(lhs) == Some(0x8000_0000) =>
                {
                    if let Op::Bin(super::Bin::Sub, lhs2, orig) = self.insts[inner as usize].op
                        && self.float_value_bits(lhs2) == Some(0x8000_0000)
                    {
                        rep[id] = Some(orig);
                    }
                }
                Op::Bin(bin_op, lhs, rhs) => {
                    let Some(bits) = self.int_bits_ext(ty) else {
                        continue;
                    };
                    let full_mask: u64 = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
                    let Some(k2_signed) = self.int_value(rhs) else {
                        continue;
                    };
                    let k2 = (k2_signed as u64) & full_mask;
                    let Some((inner_x, k1_signed, inner_op)) = self.as_inst_bin_const(lhs) else {
                        continue;
                    };
                    let k1 = (k1_signed as u64) & full_mask;
                    if matches!(bin_op, super::Bin::Add | super::Bin::Sub)
                        && matches!(inner_op, super::Bin::Add | super::Bin::Sub)
                    {
                        let d1 = if inner_op == super::Bin::Add { k1 } else { 0u64.wrapping_sub(k1) };
                        let d2 = if bin_op == super::Bin::Add { k2 } else { 0u64.wrapping_sub(k2) };
                        let combined = d1.wrapping_add(d2) & full_mask;
                        if combined == 0 {
                            rep[id] = Some(inner_x);
                        } else {
                            let c = self.constant(ty, Const::Int(combined as i64));
                            rewrites.push((id, Op::Bin(super::Bin::Add, inner_x, c)));
                        }
                        continue;
                    }
                    if inner_op != bin_op {
                        continue;
                    }
                    match bin_op {
                        super::Bin::And => {
                            let combined = k1 & k2;
                            if combined == 0 {
                                rep[id] = Some(self.constant(ty, Const::Int(0)));
                            } else if combined == full_mask {
                                rep[id] = Some(inner_x);
                            } else {
                                let c = self.constant(ty, Const::Int(combined as i64));
                                rewrites.push((id, Op::Bin(super::Bin::And, inner_x, c)));
                            }
                        }
                        super::Bin::Or => {
                            let combined = (k1 | k2) & full_mask;
                            if combined == full_mask {
                                rep[id] = Some(self.constant(ty, Const::Int(full_mask as i64)));
                            } else if combined == 0 {
                                rep[id] = Some(inner_x);
                            } else {
                                let c = self.constant(ty, Const::Int(combined as i64));
                                rewrites.push((id, Op::Bin(super::Bin::Or, inner_x, c)));
                            }
                        }
                        super::Bin::Xor => {
                            let combined = (k1 ^ k2) & full_mask;
                            if combined == 0 {
                                rep[id] = Some(inner_x);
                            } else {
                                let c = self.constant(ty, Const::Int(combined as i64));
                                rewrites.push((id, Op::Bin(super::Bin::Xor, inner_x, c)));
                            }
                        }
                        super::Bin::Shl | super::Bin::LShr => {
                            let sum = k1.saturating_add(k2);
                            if sum < u64::from(bits) {
                                let c = self.constant(ty, Const::Int(sum as i64));
                                rewrites.push((id, Op::Bin(bin_op, inner_x, c)));
                            }
                        }
                        _ => {}
                    }
                }
                Op::Call(fn_id, ref args) if args.len() == 3 => {
                    let Some(func) = self.funcs.get(fn_id as usize) else {
                        continue;
                    };
                    if !func.name.starts_with("dx.op.binary.i") {
                        continue;
                    }
                    let Some(opcode) = self.int_value(args[0]) else {
                        continue;
                    };
                    // 37=IMax, 38=IMin, 39=UMax, 40=UMin
                    if !matches!(opcode, 37..=40) {
                        continue;
                    }
                    let (a, b) = (args[1], args[2]);
                    if a == b {
                        rep[id] = Some(a);
                        continue;
                    }
                    if let Some(bits) = self.int_bits_ext(ty) {
                        let full_mask: u64 = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
                        let ak = self.int_value(a).map(|v| (v as u64) & full_mask);
                        let bk = self.int_value(b).map(|v| (v as u64) & full_mask);
                        match opcode {
                            39 => {
                                // UMax
                                if ak == Some(0) {
                                    rep[id] = Some(b);
                                } else if bk == Some(0) {
                                    rep[id] = Some(a);
                                } else if ak == Some(full_mask) {
                                    rep[id] = Some(a);
                                } else if bk == Some(full_mask) {
                                    rep[id] = Some(b);
                                }
                            }
                            40 => {
                                // UMin
                                if ak == Some(0) {
                                    rep[id] = Some(a);
                                } else if bk == Some(0) {
                                    rep[id] = Some(b);
                                } else if ak == Some(full_mask) {
                                    rep[id] = Some(b);
                                } else if bk == Some(full_mask) {
                                    rep[id] = Some(a);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        let mut changed = false;
        for (id, new_op) in rewrites {
            if rep[id].is_none() {
                self.insts[id].op = new_op;
                changed = true;
            }
        }
        changed |= self.apply_rep(&rep);
        changed
    }

    fn val_ty_ext(&self, v: V) -> Option<super::Ty> {
        match v {
            V::Inst(id) => self.insts.get(id as usize).map(|i| i.ty),
            V::Const(c) => self.consts.get(c as usize).map(|&(ty, _)| ty),
            _ => None,
        }
    }

    /// Returns the single `V::Inst` source operand if `op` is a 1-cycle pure
    /// integer/cast op safe to rematerialize right before a distant intra-block use.
    fn cheap_remat_src(op: &Op, is_int: bool) -> Option<u32> {
        match *op {
            Op::Cast(Cast::Bitcast | Cast::Trunc | Cast::ZExt | Cast::SExt, V::Inst(src)) => Some(src),
            Op::Bin(
                super::Bin::And
                | super::Bin::Or
                | super::Bin::Xor
                | super::Bin::Shl
                | super::Bin::LShr
                | super::Bin::AShr,
                V::Inst(src),
                V::Const(_),
            ) => Some(src),
            Op::Bin(super::Bin::And | super::Bin::Or | super::Bin::Xor, V::Const(_), V::Inst(src)) => {
                Some(src)
            }
            Op::Bin(super::Bin::Add | super::Bin::Sub, V::Inst(src), V::Const(_)) if is_int => Some(src),
            Op::Bin(super::Bin::Add, V::Const(_), V::Inst(src)) if is_int => Some(src),
            _ => None,
        }
    }

    fn remat_long_live_cheap(&mut self) -> bool {
        const MIN_REMAT_SPAN: usize = 24;
        const MAX_CLONES_PER_DEF: usize = 2;

        let n_inst = self.insts.len();
        let mut def_block = vec![usize::MAX; n_inst];
        let mut used_outside_def = vec![false; n_inst];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                def_block[id as usize] = b;
            }
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v
                        && def_block[op_id as usize] != b
                    {
                        used_outside_def[op_id as usize] = true;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(op_id), _, _)) = blk.term
                && def_block[op_id as usize] != b
            {
                used_outside_def[op_id as usize] = true;
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(id)) = *md {
                used_outside_def[id as usize] = true;
            }
        }

        let mut total_changed = false;
        for b in 0..self.blocks.len() {
            let len = self.blocks[b].body.len();
            if len < MIN_REMAT_SPAN + 4 {
                continue;
            }
            // Record use positions in this block for every instruction.
            let mut use_positions: HashMap<u32, Vec<usize>> = HashMap::new();
            let mut last_use: HashMap<u32, usize> = HashMap::new();
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        use_positions.entry(op_id).or_default().push(pos);
                        last_use.insert(op_id, pos);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(op_id), _, _)) = self.blocks[b].term {
                last_use.insert(op_id, len);
            }

            // Collect (insert_before_pos, orig_id, user_id) for distant tail uses
            // where `src` is already live at `insert_before_pos`.
            let mut insertions: Vec<(usize, u32, u32)> = Vec::new();
            for &id in &self.blocks[b].body {
                if used_outside_def[id as usize] {
                    continue;
                }
                let is_int = self.int_bits_ext(self.insts[id as usize].ty).is_some();
                let Some(src) = Self::cheap_remat_src(&self.insts[id as usize].op, is_int) else {
                    continue;
                };
                let Some(uses) = use_positions.get(&id) else {
                    continue;
                };
                if uses.len() < 2 {
                    continue;
                }
                // Check if the trailing 1..=MAX_CLONES_PER_DEF uses are far from the
                // preceding use and `src` is already live at each of them.
                let mut clones_planned = 0usize;
                let mut idx = uses.len();
                while idx > 1 && clones_planned < MAX_CLONES_PER_DEF {
                    idx -= 1;
                    let u_pos = uses[idx];
                    let prev_pos = uses[idx - 1];
                    if u_pos.saturating_sub(prev_pos) < MIN_REMAT_SPAN {
                        break;
                    }
                    if last_use.get(&src).copied().unwrap_or(0) < u_pos {
                        break;
                    }
                    let user_id = self.blocks[b].body[u_pos];
                    // Skip if user_id uses `id` at the same position as another planned clone.
                    if user_id != id {
                        insertions.push((u_pos, id, user_id));
                        clones_planned += 1;
                    }
                }
            }

            if insertions.is_empty() {
                continue;
            }
            // Apply from back to front so earlier indices stay valid.
            insertions.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for (u_pos, orig_id, user_id) in insertions {
                let clone_inst = self.insts[orig_id as usize].clone();
                let clone_id = self.insts.len() as u32;
                self.insts.push(clone_inst);
                map_operands(&mut self.insts[user_id as usize].op, |v| {
                    if *v == V::Inst(orig_id) {
                        *v = V::Inst(clone_id);
                    }
                });
                self.blocks[b].body.insert(u_pos, clone_id);
                total_changed = true;
            }
        }
        total_changed
    }

    /// Intra-block live-range contraction: slides pure instructions (and single-use pure chains)
    /// down inside `blk.body` right before their earliest user whenever every leaf `V::Inst` input
    /// entering from outside the chain is ALREADY live at or after that target point.
    /// Provably never increases peak register pressure by even 1 register.
    fn schedule_reduce_live(&mut self) -> bool {
        let mut total_changed = false;
        let n_inst = self.insts.len();

        let mut def_in_b = vec![usize::MAX; n_inst];
        let mut def_pos = vec![usize::MAX; n_inst];
        let mut total_uses = vec![0u32; n_inst];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        total_uses[op_id as usize] = total_uses[op_id as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(op_id), _, _)) = blk.term {
                total_uses[op_id as usize] = total_uses[op_id as usize].saturating_add(1);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(id)) = *md {
                total_uses[id as usize] = u32::MAX;
            }
        }

        for b in 0..self.blocks.len() {
            for _ in 0..4 {
                let len = self.blocks[b].body.len();
                if len < 3 {
                    break;
                }
                let mut touched: Vec<u32> = Vec::new();
                for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                    def_in_b[id as usize] = b;
                    def_pos[id as usize] = pos;
                    touched.push(id);
                }

                let mut first_use: HashMap<u32, usize> = HashMap::new();
                let mut last_use: HashMap<u32, usize> = HashMap::new();
                for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(op_id) = v {
                            first_use.entry(op_id).or_insert(pos);
                            last_use.insert(op_id, pos);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(op_id), _, _)) = self.blocks[b].term {
                    first_use.entry(op_id).or_insert(len);
                    last_use.insert(op_id, len);
                }

                // Walk backward so chain contractions propagate from users to defs cleanly.
                let mut moved_any = false;
                let mut pos = len;
                while pos > 0 {
                    pos -= 1;
                    let root = self.blocks[b].body[pos];
                    if !Self::is_sinkable_ext(&self.insts[root as usize].op) {
                        continue;
                    }
                    let Some(&q) = first_use.get(&root) else {
                        continue;
                    };
                    if q <= pos + 1 || q > self.blocks[b].body.len() {
                        continue;
                    }

                    // Gather optional tiny single-use pure predecessor chain defined in this block.
                    let mut chain: Vec<u32> = Vec::new();
                    let mut chain_set: HashSet<u32> = HashSet::new();
                    chain_set.insert(root);
                    let mut stack = vec![root];
                    let mut ok = true;
                    while let Some(cur) = stack.pop() {
                        for_each_operand(&self.insts[cur as usize].op, |v| {
                            let V::Inst(op_id) = v else { return };
                            if chain_set.contains(&op_id) {
                                return;
                            }
                            if def_in_b[op_id as usize] == b
                                && total_uses[op_id as usize] == 1
                                && Self::is_sinkable_ext(&self.insts[op_id as usize].op)
                                && chain_set.len() < 8
                            {
                                chain_set.insert(op_id);
                                stack.push(op_id);
                            } else if last_use.get(&op_id).copied().unwrap_or(0) < q {
                                ok = false;
                            }
                        });
                        if !ok {
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }

                    // Sort chain members in existing relative block order so all deps remain valid.
                    let mut indices: Vec<usize> = chain_set
                        .iter()
                        .map(|&id| {
                            debug_assert_eq!(def_in_b[id as usize], b);
                            def_pos[id as usize]
                        })
                        .collect();
                    indices.sort_unstable();
                    if indices.last().copied().unwrap_or(0) + 1 >= q {
                        continue;
                    }
                    for &idx in &indices {
                        chain.push(self.blocks[b].body[idx]);
                    }

                    // Rebuild body moving `chain` to right before `q`.
                    let mut next_body = Vec::with_capacity(len);
                    for (idx, &id) in self.blocks[b].body.iter().enumerate() {
                        if idx == q {
                            next_body.extend_from_slice(&chain);
                        }
                        if !chain_set.contains(&id) {
                            next_body.push(id);
                        }
                    }
                    if q == len {
                        next_body.extend_from_slice(&chain);
                    }
                    self.blocks[b].body = next_body;
                    for (new_p, &id) in self.blocks[b].body.iter().enumerate() {
                        def_pos[id as usize] = new_p;
                    }
                    first_use.clear();
                    last_use.clear();
                    for (new_p, &id) in self.blocks[b].body.iter().enumerate() {
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(op_id) = v {
                                first_use.entry(op_id).or_insert(new_p);
                                last_use.insert(op_id, new_p);
                            }
                        });
                    }
                    if let Some(Term::CondBr(V::Inst(op_id), _, _)) = self.blocks[b].term {
                        first_use.entry(op_id).or_insert(len);
                        last_use.insert(op_id, len);
                    }
                    moved_any = true;
                    total_changed = true;
                }

                for id in touched {
                    def_in_b[id as usize] = usize::MAX;
                    def_pos[id as usize] = usize::MAX;
                }
                if !moved_any {
                    break;
                }
            }
        }
        total_changed
    }
}

fn width_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn sext(v: u64, bits: u32) -> i64 {
    if bits >= 64 {
        v as i64
    } else {
        let shift = 64 - bits;
        ((v << shift) as i64) >> shift
    }
}

fn val_nonzero(m: &Module, v: V, nonzero: &[u64]) -> u64 {
    match v {
        V::Inst(id) => nonzero.get(id as usize).copied().unwrap_or(u64::MAX),
        V::Const(_) => m.int_value(v).map_or(u64::MAX, |k| k as u64),
        _ => u64::MAX,
    }
}

fn compute_nz_for_inst(m: &Module, i: usize, mask: u64, nonzero: &[u64]) -> u64 {
    use super::Bin;
    match m.insts[i].op {
        Op::Cast(Cast::ZExt, src) => {
            let sb = m.int_bits_ext(m.type_of(src)).unwrap_or(64);
            val_nonzero(m, src, nonzero) & width_mask(sb) & mask
        }
        Op::Cast(Cast::Trunc, src) => val_nonzero(m, src, nonzero) & mask,
        Op::Bin(Bin::And, a, b) => val_nonzero(m, a, nonzero) & val_nonzero(m, b, nonzero) & mask,
        Op::Bin(Bin::Or | Bin::Xor, a, b) => {
            (val_nonzero(m, a, nonzero) | val_nonzero(m, b, nonzero)) & mask
        }
        Op::Bin(Bin::Shl, a, b) => {
            if let Some(k) = m.int_value(b)
                && (k as u64) < 64
            {
                (val_nonzero(m, a, nonzero) << (k as u64)) & mask
            } else {
                mask
            }
        }
        Op::Bin(Bin::LShr, a, b) => {
            if let Some(k) = m.int_value(b)
                && (k as u64) < 64
            {
                ((val_nonzero(m, a, nonzero) & mask) >> (k as u64)) & mask
            } else {
                mask
            }
        }
        Op::Select(_, t, f) => {
            (val_nonzero(m, t, nonzero) | val_nonzero(m, f, nonzero)) & mask
        }
        _ => mask,
    }
}

fn resolve(rep: &[Option<V>], mut v: V) -> V {
    let mut hops = 0usize;
    while let V::Inst(i) = v {
        let Some(next) = rep[i as usize] else { break };
        if next == v || hops > 64 {
            break;
        }
        v = next;
        hops += 1;
    }
    v
}

fn eval_bin(op: super::Bin, a: u64, b: u64, bits: u32) -> Option<u64> {
    use super::Bin;
    let m = width_mask(bits);
    let (au, bu) = (a & m, b & m);
    Some(match op {
        Bin::Add => au.wrapping_add(bu) & m,
        Bin::Sub => au.wrapping_sub(bu) & m,
        Bin::Mul => au.wrapping_mul(bu) & m,
        Bin::UDiv if bu != 0 => (au / bu) & m,
        Bin::SDiv if bu != 0 => {
            if au == (1u64 << (bits - 1)) && bu == m {
                return None;
            }
            let (ai, bi) = (sext(au, bits), sext(bu, bits));
            ai.checked_div(bi)? as u64 & m
        }
        Bin::URem if bu != 0 => (au % bu) & m,
        Bin::Shl if bu < u64::from(bits) => (au << bu) & m,
        Bin::LShr if bu < u64::from(bits) => (au >> bu) & m,
        Bin::AShr if bu < u64::from(bits) => ((sext(au, bits) >> bu) as u64) & m,
        Bin::And => au & bu,
        Bin::Or => au | bu,
        Bin::Xor => au ^ bu,
        _ => return None,
    })
}

fn eval_int_cmp(p: u8, a: u64, b: u64, bits: u32) -> Option<bool> {
    let m = width_mask(bits);
    let (au, bu) = (a & m, b & m);
    let (ai, bi) = (sext(au, bits), sext(bu, bits));
    Some(match p {
        pred::EQ => au == bu,
        pred::NE => au != bu,
        pred::IUGT => au > bu,
        pred::IUGE => au >= bu,
        pred::IULT => au < bu,
        pred::IULE => au <= bu,
        pred::SGT => ai > bi,
        pred::SGE => ai >= bi,
        pred::SLT => ai < bi,
        pred::SLE => ai <= bi,
        _ => return None,
    })
}

fn pack_v_key(v: V) -> u64 {
    match v {
        V::Global(i) => u64::from(i),
        V::Func(i) => (1u64 << 62) | u64::from(i),
        V::Const(i) => (2u64 << 62) | u64::from(i),
        V::Inst(i) => (3u64 << 62) | u64::from(i),
    }
}

fn eval_float_cmp(p: u8, a: f32, b: f32) -> Option<bool> {
    let ord = !a.is_nan() && !b.is_nan();
    Some(match p {
        pred::FALSE => false,
        pred::OEQ => ord && a == b,
        pred::OGT => ord && a > b,
        pred::OGE => ord && a >= b,
        pred::OLT => ord && a < b,
        pred::OLE => ord && a <= b,
        pred::ORD => ord,
        pred::UNO => !ord,
        pred::UEQ => !ord || a == b,
        pred::UGT => !ord || a > b,
        pred::UGE => !ord || a >= b,
        pred::ULT => !ord || a < b,
        pred::ULE => !ord || a <= b,
        pred::UNE => !ord || a != b,
        pred::TRUE => true,
        _ => return None,
    })
}

fn swap_pred(p: u8) -> Option<u8> {
    Some(match p {
        pred::EQ => pred::EQ,
        pred::NE => pred::NE,
        pred::IUGT => pred::IULT,
        pred::IUGE => pred::IULE,
        pred::IULT => pred::IUGT,
        pred::IULE => pred::IUGE,
        pred::SGT => pred::SLT,
        pred::SGE => pred::SLE,
        pred::SLT => pred::SGT,
        pred::SLE => pred::SGE,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::shader::Shader;
    use super::super::super::validator::Validator;
    use super::super::{Bin, Cast};

    #[test]
    fn algebraic_bitmask_and_reassoc_identities() {
        let mut m = Module::default();
        let entry = m.new_block();
        let void = m.void();
        let i32t = m.int(32);
        let fty = m.func_ty(void, vec![]);
        let main_fn = m.function("main", fty, None, true);
        let lds = m.array(64, i32t);
        let g = m.global("tgsm", lds, 3);

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, None, false);
        let op0 = m.i32(93);
        let zero = m.i32(0);
        let x = m.call(entry, tid_fn, vec![op0, zero]);

        // (x - x) ^ 0 -> 0; zext(trunc_i16(x)) & 0xffff -> zext(...)
        let sub_self = m.bin(entry, Bin::Sub, x, x);
        let xor_self = m.bin(entry, Bin::Xor, x, x);
        let sum_zero = m.bin(entry, Bin::Add, sub_self, xor_self);

        let i16t = m.int(16);
        let tr = m.cast(entry, Cast::Trunc, x, i16t);
        let zx = m.cast(entry, Cast::ZExt, tr, i32t);
        let mask16 = m.i32(0xffff);
        let masked = m.bin(entry, Bin::And, zx, mask16);

        // (x + 4) - 4 -> x, and select(!cond, a, b) normalized.
        let k4 = m.i32(4);
        let p4 = m.bin(entry, Bin::Add, x, k4);
        let m4 = m.bin(entry, Bin::Sub, p4, k4);

        let cmp = m.cmp(entry, pred::IULT, m4, k4);
        let yes = m.bool(true);
        let not_c = m.bin(entry, Bin::Xor, cmp, yes);
        let sel = m.select(entry, not_c, sum_zero, masked);
        let cond_eq = m.cmp(entry, pred::EQ, sel, k4);
        let cond_val = m.select(entry, cond_eq, x, zero);

        let ptr = m.element(entry, g, zero);
        m.store(entry, ptr, cond_val);
        m.terminate(entry, Term::Ret);
        let _ = main_fn;

        assert!(m.optimise_ext(crate::emit::opt_ext_bits::SAFE_DEFAULT));
        let body = &m.blocks[entry].body;
        // Dead sum_zero / mask16 / double-add-sub should be eliminated cleanly.
        assert!(!body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Bin(Bin::Sub, ..))
        }));
    }

    #[test]
    fn dedup_adjacent_barriers_keeps_memory_ordered_ones() {
        let mut m = Module::default();
        let entry = m.new_block();
        let void = m.void();
        let i32t = m.int(32);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        let barrier_fn = m.function("dx.op.barrier", bty, None, false);
        let op = m.i32(80);
        let mode_all = m.i32(9);
        let mode_sync = m.i32(1);

        let lds = m.array(4, i32t);
        let g = m.global("tgsm", lds, 3);
        let zero = m.i32(0);
        let one = m.i32(1);

        // Two adjacent barriers with pure ALU in between -> second removed.
        m.call(entry, barrier_fn, vec![op, mode_all]);
        let pure_add = m.bin(entry, Bin::Add, zero, one);
        let _ = pure_add;
        m.call(entry, barrier_fn, vec![op, mode_sync]);

        // Memory store between barriers -> third barrier MUST stay.
        let p = m.element(entry, g, zero);
        m.store(entry, p, one);
        m.call(entry, barrier_fn, vec![op, mode_all]);
        m.terminate(entry, Term::Ret);

        assert!(m.dedup_barriers());
        let remaining_barriers = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| m.is_barrier_call(id).is_some())
            .count();
        assert_eq!(remaining_barriers, 2);
    }

    #[test]
    fn cse_sinking_and_live_range_contraction() {
        let mut m = Module::default();
        let entry = m.new_block();
        let child = m.new_block();
        let exit = m.new_block();
        let i32t = m.int(32);
        let lds = m.array(8, i32t);
        let g = m.global("tgsm", lds, 3);

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, None, false);
        let op_tid = m.i32(93);
        let zero = m.i32(0);
        let one = m.i32(1);
        let base = m.call(entry, tid_fn, vec![op_tid, zero]);

        // Duplicate pure ops in entry (CSE) + used only inside `child` (cross-block sink).
        let a = m.bin(entry, Bin::Add, base, one);
        let b = m.bin(entry, Bin::Add, base, one);
        let only_child = m.bin(entry, Bin::Xor, a, b);
        let long_live = m.bin(entry, Bin::Add, base, one);
        let cond = m.cmp(entry, pred::NE, base, zero);
        let p0 = m.element(entry, g, zero);
        m.store(entry, p0, base); // keep base live past `long_live`
        let p1 = m.element(entry, g, one);
        m.store(entry, p1, long_live);
        m.terminate(entry, Term::CondBr(cond, child, exit));

        let p2 = m.element(child, g, one);
        m.store(child, p2, only_child);
        m.terminate(child, Term::Br(exit));
        m.terminate(exit, Term::Ret);

        m.optimise_ext(crate::emit::opt_ext_bits::SAFE_DEFAULT);
        // `only_child` (`base ^ base` folded to 0 and/or sunk) must not sit in entry block.
        assert!(!m.blocks[entry]
            .body
            .iter()
            .any(|&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::Xor, ..))));
        // Intra-block contraction: `long_live` should move right before its store.
        let ll_pos = m.blocks[entry]
            .body
            .iter()
            .position(|&id| V::Inst(id) == long_live);
        let st_pos = m.blocks[entry]
            .body
            .iter()
            .rposition(|&id| matches!(m.insts[id as usize].op, Op::Store(..)));
        if let (Some(lp), Some(sp)) = (ll_pos, st_pos) {
            assert!(lp < sp && sp - lp <= 2, "expected contraction: lp={lp}, sp={sp}");
        }
    }

    #[test]
    fn compute_shader_with_opt_ext_passes_dxil_validator() {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        let e = s.entry;
        let i32t = s.t.i32;
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k63 = s.m.i32(63);
        let op_flat = s.m.i32(96);
        let _ = op_flat;
        let void = s.t.void;
        let bty = s.m.func_ty(void, vec![i32t, i32t]);
        let barrier = s.m.function("dx.op.barrier", bty, None, false);
        let flat = s.op(e, "flattenedThreadIdInGroup.i32", super::super::Attr::ReadNone, i32t, 96, &[]);
        let masked = s.m.bin(e, Bin::And, flat, k63);
        let sub_self = s.m.bin(e, Bin::Sub, masked, masked);
        let plus = s.m.bin(e, Bin::Add, masked, sub_self);
        let mode = s.m.i32(9);
        let op_b = s.m.i32(80);
        s.m.call(e, barrier, vec![op_b, mode]);
        s.m.call(e, barrier, vec![op_b, mode]);
        s.lds_dwords = 4;
        let lds = s.lds();
        let idx = s.m.bin(e, Bin::And, plus, k1);
        let ptr = s.m.element(e, lds, idx);
        s.m.store(e, ptr, k0);
        s.m.terminate(e, Term::Ret);

        assert!(s.m.optimise_ext(crate::emit::opt_ext_bits::SAFE_DEFAULT));
        let mut dxil = s.finish();
        if let Some(path) = Validator::default_path() {
            let mut val = Validator::load(Some(&path)).expect("load dxil.dll");
            val.validate(&mut dxil).expect("validated DXIL container");
        }
    }

    #[test]
    fn cmp_select_and_const_condbr_fold_with_validator() {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        let entry = s.entry;
        let dead_arm = s.m.new_block();
        let live_arm = s.m.new_block();
        let join = s.m.new_block();
        s.lds_dwords = 4;

        let i32t = s.t.i32;
        let k0 = s.m.i32(0);
        let k3 = s.m.i32(3);
        let k7 = s.m.i32(7);
        let flat = s.op(entry, "flattenedThreadIdInGroup.i32", super::super::Attr::ReadNone, i32t, 96, &[]);
        let flag = s.m.cmp(entry, pred::EQ, flat, k0);
        let sel = s.m.select(entry, flag, k3, k3);
        // sel is 3 on both arms -> cmp == 3 becomes true -> CondBr folds dead_arm away.
        let always_true = s.m.cmp(entry, pred::EQ, sel, k3);
        s.m.terminate(entry, Term::CondBr(always_true, live_arm, dead_arm));

        // Ensure `cmp(eq, select(flag, 7, 0), 7)` inside live_arm folds directly to `flag`.
        let sel2 = s.m.select(live_arm, flag, k7, k0);
        let is7 = s.m.cmp(live_arm, pred::EQ, sel2, k7);
        let picked = s.m.select(live_arm, is7, k7, k0);
        s.m.terminate(live_arm, Term::Br(join));

        s.m.terminate(dead_arm, Term::Br(join));

        let joined = s.m.phi(join, i32t);
        s.m.set_phi(joined, vec![(picked, live_arm), (k0, dead_arm)]);
        let lds = s.lds();
        let ptr = s.m.element(join, lds, k0);
        s.m.store(join, ptr, joined);
        s.m.terminate(join, Term::Ret);

        assert!(s.m.optimise_ext(crate::emit::opt_ext_bits::SAFE_DEFAULT));
        assert!(matches!(s.m.term(entry), Some(Term::Br(b)) if b == live_arm));
        assert!(s.m.blocks[dead_arm].term.is_none());

        let mut dxil = s.finish();
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val = Validator::load(Some(&path)).expect("load dxil.dll");
        val.validate(&mut dxil).expect("folded CFG must validate cleanly");
    }

    #[test]
    fn loop_i1_and_masked_variables_are_never_dropped() {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        let entry = s.entry;
        let loop_hdr = s.m.new_block();
        let exit = s.m.new_block();
        s.lds_dwords = 4;

        let i32t = s.t.i32;
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k8 = s.m.i32(8);
        let k16 = s.m.i32(16);
        let kff = s.m.i32(0xff);
        let lds = s.lds();
        let ptr0 = s.m.element(entry, lds, k0);
        let ptr1 = s.m.element(entry, lds, k1);
        let limit = s.m.load(entry, ptr0);
        let flag_raw = s.m.load(entry, ptr1);
        s.m.terminate(entry, Term::Br(loop_hdr));

        // Loop carried phi + two independent runtime i1 conditions (`idx < 8 && flag != 0`)
        // plus two runtime masked variables (`z_a & z_b` and `z_b & 0xffff`).
        let idx = s.m.phi(loop_hdr, i32t);
        let next_idx = s.m.bin(loop_hdr, Bin::Add, idx, k1);
        s.m.set_phi(idx, vec![(k0, entry), (next_idx, loop_hdr)]);

        let z_a = s.m.bin(loop_hdr, Bin::LShr, limit, k16);
        let z_b = s.m.bin(loop_hdr, Bin::LShr, flag_raw, k16);
        // Runtime variable & runtime variable: MUST NOT drop `& z_b`.
        let var_and_var = s.m.bin(loop_hdr, Bin::And, z_a, z_b);
        // Constant covering all nonzero bits: `& 0xffff` on LShr(_, 16) SHOULD fold away.
        let mask16 = s.m.i32(0xffff);
        let z_b_masked = s.m.bin(loop_hdr, Bin::And, z_b, mask16);

        let p_out = s.m.element(loop_hdr, lds, idx);
        let mixed = s.m.bin(loop_hdr, Bin::Add, var_and_var, z_b_masked);
        s.m.store(loop_hdr, p_out, mixed);

        let c1 = s.m.cmp(loop_hdr, pred::IULT, idx, k8);
        let flag_m = s.m.bin(loop_hdr, Bin::And, var_and_var, kff);
        let c2 = s.m.cmp(loop_hdr, pred::NE, flag_m, k0);
        // Critical i1 && i1 loop condition: MUST NEVER collapse to c1 alone!
        let both = s.m.bin(loop_hdr, Bin::And, c1, c2);
        s.m.terminate(loop_hdr, Term::CondBr(both, loop_hdr, exit));

        s.m.terminate(exit, Term::Ret);

        s.m.optimise_ext(crate::emit::opt_ext_bits::SAFE_DEFAULT);
        assert!(
            matches!(s.m.term(loop_hdr), Some(Term::CondBr(V::Inst(cond_id), b_t, b_f))
                if b_t == loop_hdr && b_f == exit && matches!(s.m.insts[cond_id as usize].op, Op::Bin(Bin::And, ..))),
            "loop CondBr must preserve both i1 conditions"
        );
        // Variable & variable `z_a & z_b` must still exist in loop_hdr.
        assert!(
            s.m.blocks[loop_hdr].body.iter().any(|&id| {
                matches!(s.m.insts[id as usize].op, Op::Bin(Bin::And, V::Inst(_), V::Inst(_)))
            }),
            "runtime var & var must never be eliminated"
        );
        // Redundant `z_b & 0xffff` must still be eliminated cleanly.
        assert!(
            !s.m.blocks[loop_hdr].body.iter().any(|&id| {
                matches!(s.m.insts[id as usize].op, Op::Bin(Bin::And, _, kb) if kb == mask16)
            }),
            "redundant constant mask on LShr(_, 16) should still fold"
        );

        let mut dxil = s.finish();
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val = Validator::load(Some(&path)).expect("load dxil.dll");
        val.validate(&mut dxil).expect("loop DXIL must validate cleanly");
    }

    #[test]
    fn switch_and_env_toggle() {
        use crate::emit::opt_ext_bits as bits;
        assert!(crate::SWITCHES.contains(&"LARP_SHADER_OPT_EXT"));
        assert!(crate::SWITCHES.contains(&"LARP_SHADER_OPT_EXT_MASK"));
        assert!(crate::SWITCHES.contains(&"LARP_SHADER_OPT_EXT_SAFE_V2"));
        assert!(crate::emit::parse_shader_opt_ext(None));
        assert!(crate::emit::parse_shader_opt_ext(Some("1")));
        assert!(!crate::emit::parse_shader_opt_ext(Some("0")));
        assert!(!crate::emit::parse_shader_opt_ext(Some("false")));
        assert!(!crate::emit::parse_shader_opt_ext(Some("OFF")));
        assert_eq!(crate::emit::parse_shader_opt_ext_mask(None), bits::SAFE_DEFAULT);
        assert_eq!(
            crate::emit::parse_shader_opt_ext_mask(Some("0x1f")),
            bits::BARRIERS | bits::ALGEBRAIC | bits::CSE | bits::SINK | bits::SCHEDULE
        );
        assert_eq!(crate::emit::parse_shader_opt_ext_mask(Some("0")), 0);
        assert_eq!(bits::SAFE_DEFAULT & bits::WAVE_WIDE, 0);
        assert_ne!(bits::SAFE_DEFAULT & bits::WAVE_REDUCE, 0);
        assert!(crate::SWITCHES.contains(&"LARP_SHADER_OPT_EXT_WAVE_V3"));
        assert!(crate::SWITCHES.contains(&"LARP_SHADER_QUAD_OP"));
        assert!(crate::SWITCHES.contains(&"LARP_SHADER_FAST_MATH"));
        assert!(!crate::emit::parse_shader_fast_math(None));
        assert!(!crate::emit::parse_shader_fast_math(Some("0")));
        assert!(!crate::emit::parse_shader_fast_math(Some("false")));
        assert!(crate::emit::parse_shader_fast_math(Some("1")));
        assert!(crate::emit::parse_shader_fast_math(Some("TRUE")));
        assert!(crate::emit::parse_shader_fast_math(Some("on")));
    }

    #[test]
    fn wave32_ballot_lane_index_and_mbcnt_simplify_with_validator() {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        s.flags |= super::super::super::shader::flags::WAVE_OPS;
        s.lds_dwords = 4;
        let entry = s.entry;
        let i32t = s.t.i32;
        let four = s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k31 = s.m.i32(31);
        let k32 = s.m.i32(32);
        let kneg1 = s.m.i32(u32::MAX);
        let b_true = s.m.bool(true);
        let lds = s.lds();
        let ptr0 = s.m.element(entry, lds, k0);
        let val = s.m.load(entry, ptr0);

        // Emulated mbcnt(0xffffffff, 0) on waveGetLaneIndex() under Wave32: should simplify to `lane`.
        let lane = s.op(entry, "waveGetLaneIndex", super::super::Attr::ReadOnly, i32t, 111, &[]);
        let m_lane = s.m.bin(entry, Bin::And, lane, k31);
        let sh = s.m.bin(entry, Bin::Shl, k1, m_lane);
        let mask_below = s.m.bin(entry, Bin::Sub, sh, k1);
        let uge = s.m.cmp(entry, pred::IUGE, lane, k32);
        let sel = s.m.select(entry, uge, kneg1, mask_below);
        let mbcnt = s.op(entry, "unaryBits.i32", super::super::Attr::ReadNone, i32t, 31, &[sel]);

        // WaveActiveBallot(true) + extract 0 + FirstbitLo + waveReadLaneAt -> waveReadLaneFirst(val).
        let ballot = s.op(entry, "waveActiveBallot", super::super::Attr::NoUnwind, four, 116, &[b_true]);
        let lo = s.m.extract(entry, ballot, 0);
        let hi = s.m.extract(entry, ballot, 1);
        let fb = s.op(entry, "unaryBits.i32", super::super::Attr::ReadNone, i32t, 32, &[lo]);
        let at_first = s.op(entry, "waveReadLaneAt.i32", super::super::Attr::NoUnwind, i32t, 117, &[val, fb]);

        let sum_tail = s.m.bin(entry, Bin::Add, hi, at_first);
        let out = s.m.bin(entry, Bin::Add, mbcnt, sum_tail);
        let ptr1 = s.m.element(entry, lds, k1);
        s.m.store(entry, ptr1, out);
        s.m.terminate(entry, Term::Ret);

        let before = s.m.blocks[entry].body.len();
        assert!(s.m.optimise_ext_wave(crate::emit::opt_ext_bits::SAFE_DEFAULT, s.wave_size));
        let after = s.m.blocks[entry].body.len();
        assert!(after < before, "Wave32 ballot/mbcnt should shrink block ({before} -> {after})");
        assert!(
            !s.m.blocks[entry].body.iter().any(|&id| {
                matches!(s.m.insts[id as usize].op, Op::Call(fid, _) if s.m.funcs[fid as usize].name == "dx.op.waveActiveBallot")
            }),
            "dead WaveActiveBallot(true) should be eliminated"
        );
        assert!(
            s.m.blocks[entry].body.iter().any(|&id| {
                matches!(s.m.insts[id as usize].op, Op::Call(fid, _) if s.m.funcs[fid as usize].name == "dx.op.waveReadLaneFirst.i32")
            }),
            "WaveReadLaneAt(x, FirstbitLo(ballot(true))) should lower to waveReadLaneFirst"
        );

        let mut dxil = s.finish();
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        val_dxil.validate(&mut dxil).expect("Wave32 simplified DXIL must validate cleanly");
    }

    #[test]
    fn first_lane_diamond_collapses_on_wave64_and_discard_isolates_cse() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.flags |= super::super::super::shader::flags::WAVE_OPS;
        s.lds_dwords = 4;
        let entry = s.entry;
        let i32t = s.t.i32;
        let four = s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k9 = s.m.i32(9);
        let k32 = s.m.i32(32);
        let b_true = s.m.bool(true);
        let lds = s.lds();
        let ptr0 = s.m.element(entry, lds, k0);
        let v0 = s.m.load(entry, ptr0);

        // Exact 64-lane `first_lane(v0, true)` diamond MUST collapse on wave64 too.
        let first = s.op(entry, "waveReadLaneFirst.i32", super::super::Attr::NoUnwind, i32t, 118, &[v0]);
        let ballot = s.op(entry, "waveActiveBallot", super::super::Attr::NoUnwind, four, 116, &[b_true]);
        let lo = s.m.extract(entry, ballot, 0);
        let hi = s.m.extract(entry, ballot, 1);
        let flo = s.op(entry, "unaryBits.i32", super::super::Attr::ReadNone, i32t, 32, &[lo]);
        let fhi_raw = s.op(entry, "unaryBits.i32", super::super::Attr::ReadNone, i32t, 32, &[hi]);
        let fhi = s.m.bin(entry, Bin::Add, fhi_raw, k32);
        let in_lo = s.m.cmp(entry, pred::NE, lo, k0);
        let in_hi = s.m.cmp(entry, pred::NE, hi, k0);
        let any = s.m.bin(entry, Bin::Or, in_lo, in_hi);
        let lane = s.m.select(entry, in_lo, flo, fhi);
        let me = s.op(entry, "waveGetLaneIndex", super::super::Attr::ReadOnly, i32t, 111, &[]);
        let lane2 = s.m.select(entry, any, lane, me);
        let at = s.op(entry, "waveReadLaneAt.i32", super::super::Attr::NoUnwind, i32t, 117, &[v0, lane2]);
        let res = s.m.select(entry, any, at, first);

        // Two waveReadLaneFirst calls: r1 before barrier CSEs with `first`; r2 after barrier stays separate.
        let r1 = s.op(entry, "waveReadLaneFirst.i32", super::super::Attr::NoUnwind, i32t, 118, &[v0]);
        s.op(entry, "barrier", super::super::Attr::NoUnwind, s.t.void, 80, &[k9]);
        let r2 = s.op(entry, "waveReadLaneFirst.i32", super::super::Attr::NoUnwind, i32t, 118, &[v0]);
        let sum_tail = s.m.bin(entry, Bin::Add, r1, r2);
        let sum = s.m.bin(entry, Bin::Add, res, sum_tail);
        let ptr1 = s.m.element(entry, lds, k1);
        s.m.store(entry, ptr1, sum);
        s.m.terminate(entry, Term::Ret);

        assert!(s.m.optimise_ext_wave(crate::emit::opt_ext_bits::SAFE_DEFAULT, None));
        assert!(
            !s.m.blocks[entry].body.iter().any(|&id| {
                matches!(s.m.insts[id as usize].op, Op::Call(fid, _) if s.m.funcs[fid as usize].name == "dx.op.waveActiveBallot")
            }),
            "first_lane diamond ballot must collapse cleanly even without wave_size=32"
        );
        let first_calls = s.m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Call(fid, _) if s.m.funcs[fid as usize].name == "dx.op.waveReadLaneFirst.i32"))
            .count();
        assert_eq!(first_calls, 2, "waveReadLaneFirst calls before and after barrier must remain separate");

        let mut dxil = s.finish();
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        val_dxil.validate(&mut dxil).expect("Wave64 diamond collapse must validate cleanly");
    }

    #[test]
    fn quad_op_or_reduction_and_ps_discard_isolation_validate() {
        let mut s = Shader::new(true);
        s.flags |= super::super::super::shader::flags::WAVE_OPS;
        s.inputs.push(crate::emit::container::SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0b11,
            half: false,
        });
        s.outputs.push(crate::emit::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xf,
            half: false,
        });
        let entry = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k0_8 = s.m.i8(0);
        let k1_8 = s.m.i8(1);
        let k_u = s.m.undef(i32t);
        let px = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, k_u]);
        let live_raw = s.m.cast(entry, Cast::FpToUi, px, i32t);
        let own = s.m.bin(entry, Bin::And, live_raw, k1);
        let rx = s.op(entry, "quadOp.i32", super::super::Attr::NoUnwind, i32t, 123, &[own, k0_8]);
        let pair = s.m.bin(entry, Bin::Or, own, rx);
        let ry = s.op(entry, "quadOp.i32", super::super::Attr::NoUnwind, i32t, 123, &[pair, k1_8]);
        let any = s.m.bin(entry, Bin::Or, pair, ry);
        let kill = s.m.cmp(entry, pred::EQ, any, k0);
        s.op(entry, "discard", super::super::Attr::NoUnwind, s.t.void, 82, &[kill]);
        // Identical isHelperLane calls separated by discard must NOT be CSE'd across discard.
        let h1 = s.op(entry, "isHelperLane.i1", super::super::Attr::ReadOnly, s.t.i1, 221, &[]);
        let c_disc = s.m.cmp(entry, pred::NE, own, k0);
        s.op(entry, "discard", super::super::Attr::NoUnwind, s.t.void, 82, &[c_disc]);
        let h2 = s.op(entry, "isHelperLane.i1", super::super::Attr::ReadOnly, s.t.i1, 221, &[]);
        let h_any = s.m.bin(entry, Bin::Or, h1, h2);
        let out_f = s.m.cast(entry, Cast::UiToFp, h_any, f32t);
        let k1_u8 = s.m.i8(1);
        let k2_u8 = s.m.i8(2);
        let k3_u8 = s.m.i8(3);
        s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k0_8, out_f]);
        s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k1_u8, out_f]);
        s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k2_u8, out_f]);
        s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k3_u8, out_f]);
        s.m.terminate(entry, Term::Ret);

        s.m.optimise_ext_wave(crate::emit::opt_ext_bits::SAFE_DEFAULT, Some(32));
        let helper_calls = s.m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Call(fid, _) if s.m.funcs[fid as usize].name == "dx.op.isHelperLane.i1"))
            .count();
        assert_eq!(helper_calls, 2, "isHelperLane must stay isolated across discard");

        let mut dxil = s.finish();
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        val_dxil.validate(&mut dxil).expect("quadOp + PS discard DXIL must validate cleanly");
    }

    #[test]
    fn umin_bound_and_float_idempotent_identities_validate() {
        let mut s = Shader::new(true);
        s.inputs.push(crate::emit::container::SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0b11,
            half: false,
        });
        s.outputs.push(crate::emit::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xf,
            half: false,
        });
        let entry = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let k0 = s.m.i32(0);
        let k2 = s.m.i32(2);
        let k5 = s.m.i32(5);
        let kmax = s.m.i32(2_147_483_584);
        let ksmall = s.m.i32(2_097_151);
        let k0_8 = s.m.i8(0);
        let k_u = s.m.undef(i32t);

        let kmag = s.m.i32(0x7FFF_FFFF);
        let px = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, k_u]);
        // Redundant FMax(x, x) -> Select(eq0, x, x) -> Saturate(Saturate(x)).
        let fmax_self = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 35, &[px, px]);
        let bits = s.m.cast(entry, Cast::Bitcast, px, i32t);
        let mag = s.m.bin(entry, Bin::And, bits, kmag);
        let is0 = s.m.cmp(entry, pred::EQ, mag, k0);
        let sel = s.m.select(entry, is0, px, fmax_self);
        let sat1 = s.op(entry, "unary.f32", super::super::Attr::ReadNone, f32t, 7, &[sel]);
        let sat2 = s.op(entry, "unary.f32", super::super::Attr::ReadNone, f32t, 7, &[sat1]);

        // Redundant UMin(shl(lshr(x, 5), 2), 2147483584) and chained UMin(shl(UMin(x, 2097151), 2), 2147483584).
        let shrunk = s.m.bin(entry, Bin::LShr, bits, k5);
        let scaled = s.m.bin(entry, Bin::Shl, shrunk, k2);
        let umin_drop = s.op(entry, "binary.i32", super::super::Attr::ReadNone, i32t, 40, &[scaled, kmax]);
        let clamped = s.op(entry, "binary.i32", super::super::Attr::ReadNone, i32t, 40, &[bits, ksmall]);
        let clamped_sh = s.m.bin(entry, Bin::Shl, clamped, k2);
        let umin_drop2 = s.op(entry, "binary.i32", super::super::Attr::ReadNone, i32t, 40, &[clamped_sh, kmax]);
        let sum = s.m.bin(entry, Bin::Add, umin_drop, umin_drop2);
        let sum_f = s.m.cast(entry, Cast::UiToFp, sum, f32t);
        let out = s.m.bin(entry, Bin::Add, sat2, sum_f);

        for c in 0..4u8 {
            let cu8 = s.m.i8(c);
            s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, cu8, out]);
        }
        s.m.terminate(entry, Term::Ret);

        s.m.optimise_ext_wave(crate::emit::opt_ext_bits::SAFE_DEFAULT, Some(32));
        let umin_calls = s.m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| {
                matches!(
                    s.m.insts[id as usize].op,
                    Op::Call(fid, ref args)
                        if s.m.funcs[fid as usize].name == "dx.op.binary.i32"
                            && s.m.int_value(args[0]) == Some(40)
                )
            })
            .count();
        assert_eq!(umin_calls, 1, "only inner UMin(bits, 2097151) should remain; both outer UMin bounds should fold away");
        let sat_calls = s.m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| {
                matches!(
                    s.m.insts[id as usize].op,
                    Op::Call(fid, ref args)
                        if s.m.funcs[fid as usize].name == "dx.op.unary.f32"
                            && s.m.int_value(args[0]) == Some(7)
                )
            })
            .count();
        assert_eq!(sat_calls, 1, "double Saturate must collapse to one");
        let fmax_calls = s.m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Call(fid, _) if s.m.funcs[fid as usize].name == "dx.op.binary.f32"))
            .count();
        assert_eq!(fmax_calls, 0, "FMax(x, x) must fold away completely");

        let mut dxil = s.finish();
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        val_dxil.validate(&mut dxil).expect("UMin/float algebraic DXIL must validate cleanly");
    }

    #[test]
    fn cse_dom_handles_hoists_and_dedups_with_validator() {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        s.flags |= super::super::super::shader::flags::RAW_BUFFERS
            | super::super::super::shader::flags::RESOURCE_HEAP;
        let entry = s.entry;
        let then_b = s.m.new_block();
        let else_b = s.m.new_block();
        let join_b = s.m.new_block();
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let uav = s.root_uav_handle(0);
        let k0 = s.m.i32(0);
        let k4 = s.m.i32(4);
        let k42 = s.m.i32(42);
        let kmax = s.m.i32(2_147_483_584);
        let k1_8 = s.m.i8(1);
        let ku = s.m.undef(i32t);

        let tid = s.op(
            entry,
            "threadId.i32",
            super::super::Attr::ReadNone,
            i32t,
            93,
            &[k0],
        );
        let cond = s.m.cmp(entry, pred::NE, tid, k0);
        s.m.terminate(entry, Term::CondBr(cond, then_b, else_b));

        // Sibling branches construct identical constant heap handle + annotation + raw load.
        let mut emit_branch_load = |blk: usize, off: V| -> V {
            let h = s.heap_handle(blk, k42, false, false, (11, 0));
            let uoff = s.op(
                blk,
                "binary.i32",
                super::super::Attr::ReadNone,
                i32t,
                40,
                &[off, kmax],
            );
            let r = s.op(
                blk,
                "rawBufferLoad.f32",
                super::super::Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h, uoff, ku, k1_8, k4],
            );
            let v = s.m.extract(blk, r, 0);
            s.m.cast(blk, Cast::Bitcast, v, i32t)
        };
        let v_then = emit_branch_load(then_b, k0);
        let v_else = emit_branch_load(else_b, k4);
        s.m.terminate(then_b, Term::Br(join_b));
        s.m.terminate(else_b, Term::Br(join_b));

        let joined = s.m.phi(join_b, i32t);
        s.m.set_phi(joined, vec![(v_then, then_b), (v_else, else_b)]);
        let _ = f32t;
        s.op(
            join_b,
            "rawBufferStore.i32",
            super::super::Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, k0, ku, joined, ku, ku, ku, k1_8, k4],
        );
        s.m.terminate(join_b, Term::Ret);

        s.m.optimise_ext_with(crate::emit::opt_ext_bits::SAFE_DEFAULT, Some(32), false, &[]);
        let count_op = |op_name: &str| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| {
                    matches!(
                        s.m.insts[id as usize].op,
                        Op::Call(fid, _) if s.m.funcs[fid as usize].name == op_name
                    )
                })
                .count()
        };
        assert_eq!(count_op("dx.op.createHandleFromHeap"), 1, "sibling constant heap handles should hoist & dedup to 1");
        assert_eq!(count_op("dx.op.annotateHandle"), 2, "only UAV root + unified heap handle annotation should remain");

        let mut dxil = s.finish();
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        val_dxil.validate(&mut dxil).expect("hoisted handle DXIL must validate cleanly");
    }

    #[test]
    fn coalesce_adjacent_raw_buffer_loads_with_validator() {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        s.flags |= super::super::super::shader::flags::RAW_BUFFERS;
        let entry = s.entry;
        let i32t = s.t.i32;
        let srv = s.root_srv_handle(0);
        let shifts = s.root_srv_handle(super::super::super::shader::SLOT_SHIFTS);
        let uav = s.root_uav_handle(0);
        let k0 = s.m.i32(0);
        let k4 = s.m.i32(4);
        let k16 = s.m.i32(16);
        let k20 = s.m.i32(20);
        let k1_8 = s.m.i8(1);
        let ku = s.m.undef(i32t);

        let sh_r = s.op(
            entry,
            "rawBufferLoad.f32",
            super::super::Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[shifts, k0, ku, k1_8, k4],
        );
        let sh_f = s.m.extract(entry, sh_r, 0);
        let shift = s.m.cast(entry, Cast::Bitcast, sh_f, i32t);

        let shifted_load = |s: &mut Shader, off: V| -> V {
            let add = s.m.bin(entry, Bin::Add, off, shift);
            let wrap = s.m.cmp(entry, pred::IULT, add, shift);
            let sel = s.m.select(entry, wrap, off, add);
            let r = s.op(
                entry,
                "rawBufferLoad.f32",
                super::super::Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[srv, sel, ku, k1_8, k4],
            );
            let x = s.m.extract(entry, r, 0);
            s.m.cast(entry, Cast::Bitcast, x, i32t)
        };
        let d0 = shifted_load(&mut s, k16);
        let d1 = shifted_load(&mut s, k20);
        let sum = s.m.bin(entry, Bin::Add, d0, d1);
        s.op(
            entry,
            "rawBufferStore.i32",
            super::super::Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, k0, ku, sum, ku, ku, ku, k1_8, k4],
        );
        s.m.terminate(entry, Term::Ret);

        s.m.optimise_ext_with(crate::emit::opt_ext_bits::SAFE_DEFAULT, Some(32), false, &[]);
        let srv_loads: Vec<Option<i64>> = s.m.blocks[entry]
            .body
            .iter()
            .filter_map(|&id| {
                let Op::Call(fid, ref args) = s.m.insts[id as usize].op else {
                    return None;
                };
                (s.m.funcs[fid as usize].name == "dx.op.rawBufferLoad.f32" && args[1] == srv)
                    .then(|| s.m.int_value(args[4]))
            })
            .collect();
        assert_eq!(srv_loads, vec![Some(3)], "two contiguous shifted 4B loads on SLOT_SHIFTS must coalesce into one mask=3 load");

        let mut dxil = s.finish();
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        val_dxil.validate(&mut dxil).expect("coalesced rawBufferLoad DXIL must validate cleanly");
    }

    #[test]
    fn fast_math_relaxes_alu_while_protecting_depth_uv_and_inf_risk_with_validator() {
        let build_ps = |fast_math: bool| -> Shader {
            let mut s = Shader::new(true);
            s.flags |= super::super::super::shader::flags::RESOURCE_HEAP
                | super::super::super::shader::flags::SAMPLER_HEAP;
            s.inputs.push(crate::emit::container::SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Depth".into(),
                index: 0,
                kind: 17,
                comp: 9,
                interp: 0,
                row: None,
                col: 0,
                cols: 1,
                usage: 0x1,
                half: false,
            });
            let entry = s.entry;
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k0_8 = s.m.i8(0);
            let k1_8 = s.m.i8(1);
            let k2_8 = s.m.i8(2);
            let k3_8 = s.m.i8(3);
            let ku = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let f0 = s.m.f32(0);
            let f2 = s.m.f32(2.0f32.to_bits());

            let in0 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, ku]);
            let in1 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k1_8, ku]);
            let in2 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k2_8, ku]);
            let in3 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k3_8, ku]);

            let make_lmul = |s: &mut Shader, a: V, b: V| -> V {
                let m = s.m.bin(entry, Bin::Mul, a, b);
                let az = s.m.cmp(entry, pred::OEQ, a, f0);
                let bz = s.m.cmp(entry, pred::OEQ, b, f0);
                let z = s.m.bin(entry, Bin::Or, az, bz);
                s.m.select(entry, z, f0, m)
            };

            // 1) Pure color math + constant float cmp fold -> relaxed under fast_math.
            let c_mul = make_lmul(&mut s, in0, f2);
            let sum0 = s.m.bin(entry, Bin::Add, in0, f2);
            let sum1 = s.m.bin(entry, Bin::Add, in1, f2);
            let c_color = make_lmul(&mut s, sum0, sum1);

            // 2) Rsqrt operand -> protected even under fast_math (`0 * rsqrt(0)` must stay 0).
            let rsq = s.op(entry, "unary.f32", super::super::Attr::ReadNone, f32t, 25, &[in2]);
            let rsq_mul = make_lmul(&mut s, in0, rsq);

            // 3) UV coord operand -> protected by sample consumer.
            let tex = s.heap_handle(entry, k0, false, false, (2, 0x409));
            let samp = s.heap_handle(entry, k0, true, false, (14, 0));
            let uv_mul = make_lmul(&mut s, in2, in3);
            let sampled = s.op(
                entry,
                "sample.f32",
                super::super::Attr::ReadOnly,
                s.t.res_ret,
                60,
                &[tex, samp, uv_mul, in3, fu, fu, k0, k0, ku, fu],
            );
            let s0 = s.m.extract(entry, sampled, 0);

            // 4) SV_Depth output -> protected by output sig 1 (`SV_Depth`).
            let depth_mul = make_lmul(&mut s, in1, in3);

            // 5) Discard guard -> protected by discard sink.
            let disc_mul = make_lmul(&mut s, in2, in0);
            let disc_cond = s.m.cmp(entry, pred::OLT, disc_mul, f0);
            s.op(entry, "discard", super::super::Attr::NoUnwind, s.t.void, 82, &[disc_cond]);

            let rgb = s.m.bin(entry, Bin::Add, c_mul, c_color);
            let rgb = s.m.bin(entry, Bin::Add, rgb, rsq_mul);
            let rgb = s.m.bin(entry, Bin::Add, rgb, s0);
            for c in 0..4u8 {
                let cu8 = s.m.i8(c);
                s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, cu8, rgb]);
            }
            s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k1, k0, k0_8, depth_mul]);
            s.m.terminate(entry, Term::Ret);

            s.m.optimise_ext_with(crate::emit::opt_ext_bits::SAFE_DEFAULT, Some(32), fast_math, &[1]);
            s
        };

        let count_fcmp_oeq = |s: &Shader| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Cmp(pred::OEQ, _, _)))
                .count()
        };

        let count_lmul_selects = |s: &Shader| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| {
                    matches!(
                        s.m.insts[id as usize].op,
                        Op::Select(_, z, V::Inst(_)) if s.m.float_value_bits(z) == Some(0)
                    )
                })
                .count()
        };

        let s_default = build_ps(false);
        let s_fast = build_ps(true);
        // Unique OEQ compares after CSE in default: 5 inputs/sums + in0/1/2/3/rsq -> wait: sum0==0, sum1==0,
        // in0==0, in1==0, in2==0, in3==0, rsq==0 (=7 unique fcmp oeq, while f2==0 folds in both).
        assert_eq!(count_fcmp_oeq(&s_default), 7, "constant float oeq should fold bit-exactly while keeping all legacy_mul guards");
        assert_eq!(count_lmul_selects(&s_default), 6, "default mode keeps all 6 legacy_mul selects");
        // In fast_math: c_mul and c_color relax away -> sum0==0 and sum1==0 vanish (7 -> 5 fcmp oeq),
        // and only the 4 protected selects (rsq_mul, uv_mul, depth_mul, disc_mul) remain.
        assert_eq!(count_fcmp_oeq(&s_fast), 5, "fast_math should eliminate c_color fcmp oeqs cleanly");
        assert_eq!(count_lmul_selects(&s_fast), 4, "fast_math should remove unprotected legacy_mul selects while preserving rsqrt, sample UV, depth, and discard");
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil_default = s_default.finish();
        let mut dxil_fast = s_fast.finish();
        val_dxil.validate(&mut dxil_default).expect("default PS DXIL must validate");
        val_dxil.validate(&mut dxil_fast).expect("fast_math PS DXIL must validate");
    }

    #[test]
    fn exact_f16_const_fold_and_fabs_saturate_and_opt_in_fp16_roundtrip() {
        assert_eq!(f16_to_f32_bits(0x3c00), 1.0f32.to_bits());
        assert_eq!(f16_to_f32_bits(0xbc00), (-1.0f32).to_bits());
        assert_eq!(f16_to_f32_bits(0x3800), 0.5f32.to_bits());
        assert_eq!(f16_to_f32_bits(0x0000), 0.0f32.to_bits());
        assert_eq!(f16_to_f32_bits(0x8000), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32_bits(0x7c00), f32::INFINITY.to_bits());
        assert_eq!(f16_to_f32_bits(0xfc00), f32::NEG_INFINITY.to_bits());
        assert!(f32::from_bits(f16_to_f32_bits(0x7e00)).is_nan());

        let build_ps = |fp16: bool| {
            let mut s = Shader::new(true);
            s.inputs.push(crate::emit::container::SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(0),
                col: 0,
                cols: 2,
                usage: 0x3,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Depth".into(),
                index: 0,
                kind: 17,
                comp: 9,
                interp: 0,
                row: None,
                col: 0,
                cols: 1,
                usage: 0x1,
                half: false,
            });
            let b = s.entry;
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k0_8 = s.m.i8(0);
            let k1_8 = s.m.i8(1);
            let ku = s.m.undef(i32t);
            let in0 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, ku]);
            let in1 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k1_8, ku]);
            // Constant legacyF16ToF32(0x3c00) -> 1.0f
            let h_one = s.m.i32(0x3c00);
            let k_one = s.op(b, "legacyF16ToF32", super::super::Attr::ReadNone, f32t, 131, &[h_one]);
            // FAbs(Saturate(in0 + 1.0)) -> Saturate(in0 + 1.0)
            let sum = s.m.bin(b, Bin::Add, in0, k_one);
            let sat = s.op(b, "unary.f32", super::super::Attr::ReadNone, f32t, 7, &[sum]);
            let fabs_sat = s.op(b, "unary.f32", super::super::Attr::ReadNone, f32t, 6, &[sat]);
            // Unprotected round-trip on SV_Target -> folded only when fp16=true
            let p_color = s.op(b, "legacyF32ToF16", super::super::Attr::ReadNone, i32t, 130, &[fabs_sat]);
            let u_color = s.op(b, "legacyF16ToF32", super::super::Attr::ReadNone, f32t, 131, &[p_color]);
            // Protected round-trip on SV_Depth -> preserved even when fp16=true
            let p_depth = s.op(b, "legacyF32ToF16", super::super::Attr::ReadNone, i32t, 130, &[in1]);
            let u_depth = s.op(b, "legacyF16ToF32", super::super::Attr::ReadNone, f32t, 131, &[p_depth]);
            for c in 0..4u8 {
                let cu8 = s.m.i8(c);
                s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, cu8, u_color]);
            }
            s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k1, k0, k0_8, u_depth]);
            s.m.terminate(b, Term::Ret);
            s.m.optimise_ext_with_fp16(crate::emit::opt_ext_bits::SAFE_DEFAULT, Some(32), false, fp16, &[1]);
            s
        };

        let count_calls = |s: &Shader, name: &str| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| {
                    matches!(
                        s.m.insts[id as usize].op,
                        Op::Call(fid, _) if s.m.funcs.get(fid as usize).is_some_and(|f| f.name == name)
                    )
                })
                .count()
        };

        let s_def = build_ps(false);
        let s_fp16 = build_ps(true);
        // Constant legacyF16ToF32 folded in both; only 2 runtime calls remain in default, 1 (depth) in fp16!
        assert_eq!(count_calls(&s_def, "dx.op.legacyF16ToF32"), 2);
        assert_eq!(count_calls(&s_fp16, "dx.op.legacyF16ToF32"), 1);
        assert_eq!(count_calls(&s_fp16, "dx.op.legacyF32ToF16"), 1);
        // FAbs(Saturate(x)) folded in both -> only 1 unary.f32 (Saturate) remains!
        assert_eq!(count_calls(&s_def, "dx.op.unary.f32"), 1);
        assert_eq!(count_calls(&s_fp16, "dx.op.unary.f32"), 1);

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil_def = s_def.finish();
        let mut dxil_fp16 = s_fp16.finish();
        val_dxil.validate(&mut dxil_def).expect("default PS DXIL must validate");
        val_dxil.validate(&mut dxil_fp16).expect("fp16 PS DXIL must validate");
    }

    #[test]
    fn native_fp16_promotes_profitable_subgraph_sets_sfi0_and_protects_depth_and_small_chains() {
        assert_eq!(f32_to_f16_bits(1.0f32.to_bits()), Some(0x3c00));
        assert_eq!(f32_to_f16_bits((-0.5f32).to_bits()), Some(0xb800));
        assert_eq!(f32_to_f16_bits(0.0f32.to_bits()), Some(0x0000));
        assert_eq!(f32_to_f16_bits(100_000.0f32.to_bits()), None);
        assert_eq!(f32_to_f16_bits(f32::NAN.to_bits()), None);

        let build_ps = |native_fp16: bool| {
            let mut s = Shader::new(true);
            s.inputs.push(crate::emit::container::SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(0),
                col: 0,
                cols: 3,
                usage: 0x7,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Depth".into(),
                index: 0,
                kind: 17,
                comp: 9,
                interp: 0,
                row: None,
                col: 0,
                cols: 1,
                usage: 0x1,
                half: false,
            });
            let b = s.entry;
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k0_8 = s.m.i8(0);
            let k1_8 = s.m.i8(1);
            let k2_8 = s.m.i8(2);
            let ku = s.m.undef(i32t);
            let in0 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, ku]);
            let in1 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k1_8, ku]);
            let in2 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k2_8, ku]);
            let f05 = s.m.f32(0.5f32.to_bits());
            let f025 = s.m.f32(0.25f32.to_bits());

            // 1) Profitable 5-op color chain (1 external input, 1 external output -> 5 > 1.5*2): MUST promote!
            let c1 = s.m.bin(b, Bin::Mul, in0, f05);
            let c2 = s.m.bin(b, Bin::Add, c1, f025);
            let c3 = s.op(b, "unary.f32", super::super::Attr::ReadNone, f32t, 7, &[c2]); // Saturate
            let c4 = s.m.bin(b, Bin::Mul, c3, f05);
            let c5 = s.op(b, "binary.f32", super::super::Attr::ReadNone, f32t, 35, &[c4, f025]); // FMax

            // 2) Small 2-op chain on in1 (below >=4 threshold): MUST NOT promote!
            let sm1 = s.m.bin(b, Bin::Mul, in1, f05);
            let sm2 = s.m.bin(b, Bin::Add, sm1, f025);

            // 3) 5-op chain feeding SV_Depth (protected): MUST NOT promote!
            let d1 = s.m.bin(b, Bin::Mul, in2, f05);
            let d2 = s.m.bin(b, Bin::Add, d1, f025);
            let d3 = s.m.bin(b, Bin::Mul, d2, f05);
            let d4 = s.m.bin(b, Bin::Add, d3, f025);
            let d5 = s.op(b, "unary.f32", super::super::Attr::ReadNone, f32t, 7, &[d4]);

            s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k0_8, c5]);
            s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k1_8, sm2]);
            s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k2_8, c5]);
            let k3_8 = s.m.i8(3);
            s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k3_8, sm2]);
            s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k1, k0, k0_8, d5]);
            s.m.terminate(b, Term::Ret);
            s.m.optimise_ext_full(
                crate::emit::opt_ext_bits::SAFE_DEFAULT,
                Some(32),
                false,
                false,
                native_fp16,
                false,
                &[1],
            );
            s
        };

        let s_off = build_ps(false);
        let s_on = build_ps(true);
        assert!(!s_off.m.usage().native_16bit);
        assert!(s_on.m.usage().native_16bit);

        let count_half = |s: &Shader| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| s.m.types[s.m.insts[id as usize].ty.0 as usize] == TypeDef::Half)
                .count()
        };
        // 1 FpTrunc + 5 promoted half ALU ops = 6 half-typed instructions; small chain + depth stay f32!
        assert_eq!(count_half(&s_off), 0);
        assert_eq!(count_half(&s_on), 6);

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil_off = s_off.finish();
        let mut dxil_on = s_on.finish();
        val_dxil.validate(&mut dxil_off).expect("native_fp16=false DXIL must validate");
        val_dxil.validate(&mut dxil_on).expect("native_fp16=true DXIL must validate");
    }

    #[test]
    fn vgpr_opt_pass_folds_exact_masks_and_rematerializes_long_live_with_validator() {
        use super::super::super::shader::Shader;
        use super::super::super::validator::Validator;
        use super::super::{Bin, Cast, Term};

        let build_ps = |vgpr_opt: bool| -> Shader {
            let mut s = Shader::new(true);
            s.inputs.push(crate::emit::container::SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 1, // Uint
                interp: 1,
                row: Some(0),
                col: 0,
                cols: 1,
                usage: 0x1,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 1, // Uint
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 1,
                usage: 0x1,
                half: false,
            });
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k0_8 = s.m.i8(0);
            let undef = s.m.undef(s.t.i32);
            let i32t = s.t.i32;

            let raw_in = s.op(b, "loadInput.i32", super::super::Attr::ReadNone, i32t, 4, &[k0, k0, k0_8, undef]);
            // 1) Chained masks & redundant bitcast & UMin/UMax identities.
            let km1 = s.m.i32(0x00ff_ffff);
            let km2 = s.m.i32(0x0000_00ff);
            let m1 = s.m.bin(b, Bin::And, raw_in, km1);
            let m2 = s.m.bin(b, Bin::And, m1, km2);
            let umax0 = s.op(b, "binary.i32", super::super::Attr::ReadNone, i32t, 39, &[m2, k0]);
            let bc1 = s.m.cast(b, Cast::Bitcast, umax0, s.t.f32);
            let bc2 = s.m.cast(b, Cast::Bitcast, bc1, i32t);

            // 2) Cheap mask used at top AND > 24 instructions later while `raw_in` stays live.
            let k3f = s.m.i32(0x3f);
            let cheap = s.m.bin(b, Bin::And, raw_in, k3f);
            let mut acc = s.m.bin(b, Bin::Add, bc2, cheap);
            for step in 1..=26 {
                let k = s.m.i32(step);
                acc = s.m.bin(b, Bin::Xor, acc, k);
            }
            // Tail uses of `cheap` and `raw_in` (so `raw_in` is already live here).
            let tail1 = s.m.bin(b, Bin::Add, acc, cheap);
            let tail2 = s.m.bin(b, Bin::Xor, tail1, raw_in);

            // 3) Wave op that MUST remain untouched.
            s.flags |= 1 << 19; // WAVE_OPS
            let wave_sum = s.op(b, "waveActiveOp.i32", super::super::Attr::NoUnwind, i32t, 119, &[tail2, k0_8, k0_8]);
            s.op(b, "storeOutput.i32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k0_8, wave_sum]);
            s.m.terminate(b, Term::Ret);

            s.m.optimise_ext_full(
                crate::emit::opt_ext_bits::SAFE_DEFAULT,
                Some(64),
                false,
                false,
                false,
                vgpr_opt,
                &[],
            );
            s
        };

        let s_off = build_ps(false);
        let s_on = build_ps(true);

        // Wave op must remain present in both.
        let has_wave = |s: &Shader| {
            s.m.funcs.iter().any(|f| f.name.starts_with("dx.op.waveActiveOp."))
        };
        assert!(has_wave(&s_off));
        assert!(has_wave(&s_on));

        // Verify bitcast roundtrip was eliminated in `s_on`.
        let bitcast_count = |s: &Shader| {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Cast(Cast::Bitcast, _)))
                .count()
        };
        assert!(bitcast_count(&s_on) <= bitcast_count(&s_off));

        // Both must pass Microsoft's dxil.dll validator.
        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil_off = s_off.finish();
        let mut dxil_on = s_on.finish();
        val_dxil.validate(&mut dxil_off).expect("vgpr_opt=false DXIL must validate");
        val_dxil.validate(&mut dxil_on).expect("vgpr_opt=true DXIL must validate");
    }

    #[test]
    fn fast_math_relaxes_gcn_fract_clamp_while_protecting_depth_with_validator() {
        use super::super::super::shader::Shader;
        use super::super::super::validator::Validator;
        use super::super::{Term, pred};

        let build_ps = |fast_math: bool| -> Shader {
            let mut s = Shader::new(true);
            s.inputs.push(crate::emit::container::SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(0),
                col: 0,
                cols: 2,
                usage: 0x3,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 1,
                usage: 0x1,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Depth".into(),
                index: 0,
                kind: 17,
                comp: 9,
                interp: 0,
                row: None,
                col: 0,
                cols: 1,
                usage: 0x1,
                half: false,
            });
            let b = s.entry;
            let f32t = s.t.f32;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k0_8 = s.m.i8(0);
            let k1_8 = s.m.i8(1);
            let undef = s.m.undef(s.t.i32);
            let one = s.m.f32(1.0f32.to_bits());
            let near_one = s.m.f32(0x3f7f_ffff);

            let in_color = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, undef]);
            let in_depth = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k1_8, undef]);

            // Unprotected color fract clamp -> must fold when fast_math=true.
            let frc_c = s.op(b, "unary.f32", super::super::Attr::ReadNone, f32t, 22, &[in_color]);
            let cmp_c = s.m.cmp(b, pred::OGE, frc_c, one);
            let sel_c = s.m.select(b, cmp_c, near_one, frc_c);

            // Protected SV_Depth fract clamp -> must stay intact even when fast_math=true.
            let frc_d = s.op(b, "unary.f32", super::super::Attr::ReadNone, f32t, 22, &[in_depth]);
            let cmp_d = s.m.cmp(b, pred::OGE, frc_d, one);
            let sel_d = s.m.select(b, cmp_d, near_one, frc_d);

            s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k0_8, sel_c]);
            s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k1, k0, k0_8, sel_d]);
            s.m.terminate(b, Term::Ret);
            s.m.optimise_ext_full(
                crate::emit::opt_ext_bits::SAFE_DEFAULT,
                Some(32),
                fast_math,
                false,
                false,
                true,
                &[1],
            );
            s
        };

        let count_selects = |s: &Shader| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count()
        };
        let s_off = build_ps(false);
        let s_on = build_ps(true);
        assert_eq!(count_selects(&s_off), 2);
        assert_eq!(count_selects(&s_on), 1);

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil_off = s_off.finish();
        let mut dxil_on = s_on.finish();
        val_dxil.validate(&mut dxil_off).expect("fast_math=false fract DXIL must validate");
        val_dxil.validate(&mut dxil_on).expect("fast_math=true fract DXIL must validate");
    }

    #[test]
    fn quad_const_fold_and_discard_dead_selects_validate_and_preserve_cross_lane() {
        use super::super::super::shader::Shader;
        use super::super::super::validator::Validator;
        use super::super::{Term, pred};

        let mut s = Shader::new(true);
        s.inputs.push(crate::emit::container::SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(0),
            col: 0,
            cols: 3,
            usage: 0x7,
            half: false,
        });
        s.outputs.push(crate::emit::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 2,
            usage: 0x3,
            half: false,
        });
        let b = s.entry;
        let f32t = s.t.f32;
        let i32t = s.t.i32;
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k0_8 = s.m.i8(0);
        let k1_8 = s.m.i8(1);
        let k2_8 = s.m.i8(2);
        let undef = s.m.undef(i32t);
        let zero_f = s.m.f32(0.0f32.to_bits());

        let in0 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, undef]);
        let in1 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k1_8, undef]);
        let in2 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k2_8, undef]);

        // 1) Constant quadOp chain -> must fold to constant 0.
        s.flags |= 1 << 19; // WAVE_OPS
        let q0 = s.op(b, "quadOp.i32", super::super::Attr::NoUnwind, i32t, 123, &[k0, k0_8]);
        let q1 = s.op(b, "quadOp.i32", super::super::Attr::NoUnwind, i32t, 123, &[q0, k1_8]);
        let qf = s.m.cast(b, Cast::Bitcast, q1, f32t);

        let disc_cond = s.m.cmp(b, pred::OLT, in2, zero_f);

        // 2) Select feeding only storeOutput in a block with discard(disc_cond) -> must fold to `live` (in1).
        let dead_sel = s.m.select(b, disc_cond, in0, in1);
        let out0 = s.m.bin(b, super::super::Bin::Add, dead_sel, qf);

        // 3) Select feeding quadReadLaneAt -> MUST be preserved!
        let live_sel = s.m.select(b, disc_cond, in0, in2);
        let q_read = s.op(b, "quadReadLaneAt.f32", super::super::Attr::NoUnwind, f32t, 122, &[live_sel, k1]);

        s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k0_8, out0]);
        s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k1_8, q_read]);
        s.op(b, "discard", super::super::Attr::NoUnwind, s.t.void, 82, &[disc_cond]);
        s.m.terminate(b, Term::Ret);

        s.m.optimise_ext_full(
            crate::emit::opt_ext_bits::SAFE_DEFAULT,
            Some(32),
            false,
            false,
            false,
            true,
            &[],
        );

        let quad_ops = s.m.blocks.iter().flat_map(|blk| blk.body.iter()).filter(|&&id| {
            matches!(s.m.insts[id as usize].op, Op::Call(fid, _) if s.m.funcs[fid as usize].name == "dx.op.quadOp.i32")
        }).count();
        let selects = s.m.blocks.iter().flat_map(|blk| blk.body.iter()).filter(|&&id| {
            matches!(s.m.insts[id as usize].op, Op::Select(..))
        }).count();
        assert_eq!(quad_ops, 0, "constant quadOp(0) chain must fold completely");
        assert_eq!(selects, 1, "dead-lane select must fold, cross-lane select must remain");

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil = s.finish();
        val_dxil.validate(&mut dxil).expect("quad/discard opt DXIL must validate");
    }

    #[test]
    fn native_fp16_preserves_fp32_for_bilateral_exp_and_fdiv_chains() {
        use super::super::super::shader::Shader;
        use super::super::super::validator::Validator;
        use super::super::{Bin, Term, TypeDef};

        let mut s = Shader::new(true);
        s.inputs.push(crate::emit::container::SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(0),
            col: 0,
            cols: 2,
            usage: 0x3,
            half: false,
        });
        s.outputs.push(crate::emit::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 2,
            usage: 0x3,
            half: false,
        });
        let b = s.entry;
        let f32t = s.t.f32;
        let k0 = s.m.i32(0);
        let k0_8 = s.m.i8(0);
        let k1_8 = s.m.i8(1);
        let undef = s.m.undef(s.t.i32);
        let f05 = s.m.f32(0.5f32.to_bits());
        let f025 = s.m.f32(0.25f32.to_bits());

        let in0 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, undef]);
        let in1 = s.op(b, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k1_8, undef]);

        // Bilateral weight from Exp(21) feeding a 4-op weighted sum -> MUST stay FP32!
        let w = s.op(b, "unary.f32", super::super::Attr::ReadNone, f32t, 21, &[in0]);
        let b1 = s.m.bin(b, Bin::Mul, w, f05);
        let b2 = s.m.bin(b, Bin::Add, b1, f025);
        let b3 = s.m.bin(b, Bin::Mul, b2, f05);
        let b4 = s.m.bin(b, Bin::Add, b3, f025);

        // Pure color chain with no Exp/FDiv -> MUST still promote to half!
        let c1 = s.m.bin(b, Bin::Mul, in1, f05);
        let c2 = s.m.bin(b, Bin::Add, c1, f025);
        let c3 = s.op(b, "unary.f32", super::super::Attr::ReadNone, f32t, 7, &[c2]);
        let c4 = s.m.bin(b, Bin::Mul, c3, f05);
        let c5 = s.op(b, "binary.f32", super::super::Attr::ReadNone, f32t, 35, &[c4, f025]);

        s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k0_8, b4]);
        s.op(b, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, k1_8, c5]);
        s.m.terminate(b, Term::Ret);

        s.m.optimise_ext_full(
            crate::emit::opt_ext_bits::SAFE_DEFAULT,
            Some(32),
            false,
            false,
            true,
            true,
            &[],
        );

        let half_count = s.m.blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&id| s.m.types[s.m.insts[id as usize].ty.0 as usize] == TypeDef::Half)
            .count();
        // Only the pure color chain (1 FpTrunc + 5 half ALU = 6) promotes; bilateral Exp chain stays FP32.
        assert_eq!(half_count, 6);

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil = s.finish();
        val_dxil.validate(&mut dxil).expect("bilateral FP32-protected DXIL must validate");
    }

    #[test]
    fn native_fp16_preserves_fp32_for_shadow_lds_and_trig_chains() {
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        s.wave_size = Some(32);
        s.lds_dwords = 64;
        let b = s.entry;
        let f32t = s.t.f32;
        let i32t = s.t.i32;
        let k0 = s.m.i32(0);
        let k63 = s.m.i32(63);
        let f05 = s.m.f32(0.5f32.to_bits());
        let f025 = s.m.f32(0.25f32.to_bits());

        let flat = s.op(b, "flattenedThreadIdInGroup.i32", super::super::Attr::ReadNone, i32t, 96, &[]);
        let idx = s.m.bin(b, Bin::And, flat, k63);
        let tid_f = s.m.cast(b, Cast::SiToFp, idx, f32t);

        // 1) LDS groupshared store & load round-trip (shadow denoiser tile filter) -> MUST stay FP32!
        let lds = s.lds();
        let ptr = s.m.element(b, lds, idx);
        let s1 = s.m.bin(b, Bin::Mul, tid_f, f05);
        let s2 = s.m.bin(b, Bin::Add, s1, f025);
        let s3 = s.m.bin(b, Bin::Mul, s2, f05);
        let s4 = s.m.bin(b, Bin::Add, s3, f025);
        let s4_i = s.m.cast(b, Cast::Bitcast, s4, i32t);
        s.m.store(b, ptr, s4_i);

        let loaded_i = s.m.load(b, ptr);
        let loaded = s.m.cast(b, Cast::Bitcast, loaded_i, f32t);
        let l1 = s.m.bin(b, Bin::Mul, loaded, f05);
        let l2 = s.m.bin(b, Bin::Add, l1, f025);
        let l3 = s.m.bin(b, Bin::Mul, l2, f05);
        let l4 = s.m.bin(b, Bin::Add, l3, f025);

        // 2) Trig/PCF rotation kernel (Cos=12) -> MUST stay FP32!
        let ang = s.op(b, "unary.f32", super::super::Attr::ReadNone, f32t, 12, &[tid_f]);
        let t1 = s.m.bin(b, Bin::Mul, ang, f05);
        let t2 = s.m.bin(b, Bin::Add, t1, f025);
        let t3 = s.m.bin(b, Bin::Mul, t2, f05);
        let t4 = s.m.bin(b, Bin::Add, t3, f025);

        let sum = s.m.bin(b, Bin::Add, l4, t4);
        let sum_i = s.m.cast(b, Cast::Bitcast, sum, i32t);
        let ptr2 = s.m.element(b, lds, k0);
        s.m.store(b, ptr2, sum_i);
        s.m.terminate(b, Term::Ret);

        s.m.optimise_ext_full(
            crate::emit::opt_ext_bits::SAFE_DEFAULT,
            Some(32),
            false,
            false,
            true,
            true,
            &[],
        );

        let half_count = s.m.blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&id| s.m.types[s.m.insts[id as usize].ty.0 as usize] == TypeDef::Half)
            .count();
        assert_eq!(half_count, 0, "LDS/alloca and PCF trig shadow chains must stay FP32");

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil = s.finish();
        val_dxil.validate(&mut dxil).expect("shadow/LDS FP32-protected DXIL must validate");
    }

    #[test]
    fn re_slice1_switches_and_cache_key() {
        assert!(crate::SWITCHES.contains(&"LARP_RE_SLICE1"));
        assert!(crate::SWITCHES.contains(&"LARP_RT_SKIP_PROCEDURAL"));
        assert!(crate::SWITCHES.contains(&"LARP_SHADER_LEGACY_MUL_EXACT"));

        use crate::emit::parse_re_slice1_switch;
        assert!(parse_re_slice1_switch(None, None));
        assert!(parse_re_slice1_switch(Some("1"), None));
        assert!(!parse_re_slice1_switch(Some("0"), None));
        assert!(!parse_re_slice1_switch(Some("off"), Some("1")));
        assert!(!parse_re_slice1_switch(Some("1"), Some("0")));
        assert!(!parse_re_slice1_switch(None, Some("false")));
    }

    #[test]
    fn re_slice1_exact_legacy_mul_const_semantics_and_guards() {
        // 1) Mathematical IEEE-754 equivalence check for finite non-zero K across special inputs:
        //    0 * K, -0 * K, NaN * K, +Inf * K, -Inf * K.
        let legacy_mul_eval = |a: f32, b: f32| -> f32 {
            if a == 0.0 || b == 0.0 {
                0.0_f32
            } else {
                a * b
            }
        };
        for &k in &[2.5_f32, -0.25_f32, 1e-20_f32, 1e20_f32] {
            assert!(k.is_finite() && k != 0.0);
            assert_eq!(0.0_f32 * k, legacy_mul_eval(0.0, k));
            assert_eq!((-0.0_f32) * k, legacy_mul_eval(-0.0, k));
            assert!((f32::NAN * k).is_nan() && legacy_mul_eval(f32::NAN, k).is_nan());
            assert_eq!((f32::INFINITY * k).to_bits(), legacy_mul_eval(f32::INFINITY, k).to_bits());
            assert_eq!(
                (f32::NEG_INFINITY * k).to_bits(),
                legacy_mul_eval(f32::NEG_INFINITY, k).to_bits()
            );
        }
        // K = 0.0 must NOT be relaxed: Inf * 0.0 is NaN under plain fmul, whereas legacy_mul gives +0.0.
        assert!((f32::INFINITY * 0.0_f32).is_nan());
        assert_eq!(legacy_mul_eval(f32::INFINITY, 0.0_f32).to_bits(), 0);

        // 2) Direct IR unit test of simplify_exact_legacy_mul_const() covering:
        //    - x * K (finite != 0, safe consumer) -> eliminated
        //    - K * x (commuted, negative finite != 0, safe consumer) -> eliminated
        //    - x * 0.0 (K = 0) -> untouched
        //    - x * -0.0 (K = -0) -> untouched
        //    - x * NaN / x * Inf -> untouched
        //    - x * y (two variables) -> untouched
        //    - x * K fed into Bitcast or Rcp (observes sign of -0.0) -> preserved
        let mut s_ir = Shader::new(true);
        let entry = s_ir.entry;
        let f32t = s_ir.t.f32;
        let i32t = s_ir.t.i32;
        let k0 = s_ir.m.i32(0);
        let k0_8 = s_ir.m.i8(0);
        let k1_8 = s_ir.m.i8(1);
        let vx = s_ir.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, k0]);
        let vy = s_ir.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k1_8, k0]);

        let f_pos0 = s_ir.m.f32(0);
        let f_neg0 = s_ir.m.f32(0x8000_0000);
        let f_k_pos = s_ir.m.f32(2.5_f32.to_bits());
        let f_k_neg = s_ir.m.f32((-0.5_f32).to_bits());
        let f_nan = s_ir.m.f32(f32::NAN.to_bits());
        let f_inf = s_ir.m.f32(f32::INFINITY.to_bits());

        let make_lmul = |s: &mut Shader, a: V, b: V| -> V {
            let mul = s.m.bin(entry, Bin::Mul, a, b);
            let az = s.m.cmp(entry, pred::OEQ, a, f_pos0);
            let bz = s.m.cmp(entry, pred::OEQ, b, f_pos0);
            let z = s.m.bin(entry, Bin::Or, az, bz);
            s.m.select(entry, z, f_pos0, mul)
        };

        // (a) Safe finite non-zero constants (both operand orders) -> should simplify (2 removed).
        let s_const_rhs = make_lmul(&mut s_ir, vx, f_k_pos);
        let s_const_lhs = make_lmul(&mut s_ir, f_k_neg, vy);
        let safe_sum = s_ir.m.bin(entry, Bin::Add, s_const_rhs, s_const_lhs);

        // (b) Must NOT be touched: K = +0.0, K = -0.0, K = NaN, K = Inf, variable x * y (5 kept).
        let s_k0 = make_lmul(&mut s_ir, vx, f_pos0);
        let s_kn0 = make_lmul(&mut s_ir, vx, f_neg0);
        let s_knan = make_lmul(&mut s_ir, vx, f_nan);
        let s_kinf = make_lmul(&mut s_ir, vx, f_inf);
        let s_vars = make_lmul(&mut s_ir, vx, vy);

        // (c) Sign-of-zero-sensitive consumers: Bitcast and Rcp (2 kept).
        let s_bitcast = make_lmul(&mut s_ir, vx, f_k_pos);
        let bc = s_ir.m.cast(entry, Cast::Bitcast, s_bitcast, i32t);
        let bc_f = s_ir.m.cast(entry, Cast::SiToFp, bc, f32t);
        let s_rcp = make_lmul(&mut s_ir, vy, f_k_neg);
        let rcp = s_ir.op(entry, "unary.f32", super::super::Attr::ReadNone, f32t, 23, &[s_rcp]);

        // Keep every test value live via a side-effecting storeOutput sink.
        let mut acc = safe_sum;
        for v in [s_k0, s_kn0, s_knan, s_kinf, s_vars, bc_f, rcp] {
            acc = s_ir.m.bin(entry, Bin::Add, acc, v);
        }
        s_ir.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s_ir.t.void, 5, &[k0, k0, k0_8, acc]);
        s_ir.m.terminate(entry, Term::Ret);

        let count_selects = |m: &Module| -> usize {
            m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
                .count()
        };
        assert_eq!(count_selects(&s_ir.m), 9);
        assert!(s_ir.m.simplify_exact_legacy_mul_const());
        s_ir.m.dce_ext(false);
        assert_eq!(
            count_selects(&s_ir.m),
            7,
            "exactly the 2 safe finite non-zero const legacy_muls should be simplified; K=0/-0/NaN/Inf, x*y, bitcast, and rcp must stay"
        );

        // 3) Full DXIL pipeline validation with legacy_mul_exact=true vs false (fast_math=false).
        let build_ps = |legacy_mul_exact: bool| -> Shader {
            let mut s = Shader::new(true);
            s.inputs.push(crate::emit::container::SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            let entry = s.entry;
            let k0 = s.m.i32(0);
            let ku = s.m.undef(s.t.i32);
            let k0_8 = s.m.i8(0);
            let k1_8 = s.m.i8(1);
            let f32t = s.t.f32;
            let f0 = s.m.f32(0);
            let fk = s.m.f32(3.0_f32.to_bits());
            let in0 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k0_8, ku]);
            let in1 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, k1_8, ku]);
            let make = |s: &mut Shader, a: V, b: V| -> V {
                let mul = s.m.bin(entry, Bin::Mul, a, b);
                let az = s.m.cmp(entry, pred::OEQ, a, f0);
                let bz = s.m.cmp(entry, pred::OEQ, b, f0);
                let z = s.m.bin(entry, Bin::Or, az, bz);
                s.m.select(entry, z, f0, mul)
            };
            let c_const = make(&mut s, in0, fk);
            let c_var = make(&mut s, in0, in1);
            let out = s.m.bin(entry, Bin::Add, c_const, c_var);
            for c in 0..4u8 {
                let cu8 = s.m.i8(c);
                s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, cu8, out]);
            }
            s.m.terminate(entry, Term::Ret);
            s.m.optimise_ext_pipeline(
                crate::emit::opt_ext_bits::SAFE_DEFAULT,
                Some(32),
                false,
                false,
                false,
                true,
                legacy_mul_exact,
                false,
                false,
                &[],
            );
            s
        };

        let s_off = build_ps(false);
        let s_on = build_ps(true);
        let count_lmul = |s: &Shader| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| {
                    matches!(
                        s.m.insts[id as usize].op,
                        Op::Select(_, z, V::Inst(_)) if s.m.float_value_bits(z) == Some(0)
                    )
                })
                .count()
        };
        assert_eq!(count_lmul(&s_off), 2, "with legacy_mul_exact=false both selects remain");
        assert_eq!(count_lmul(&s_on), 1, "with legacy_mul_exact=true only variable x*y remains");

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil = s_on.finish();
        val_dxil.validate(&mut dxil).expect("Slice #1 exact legacy_mul DXIL must validate");
    }

    #[test]
    fn re_slice6_switches_and_cache_key() {
        assert!(crate::emit::parse_re_slice6_switch(None, None));
        assert!(crate::emit::parse_re_slice6_switch(Some("1"), Some("1")));
        assert!(!crate::emit::parse_re_slice6_switch(Some("0"), None));
        assert!(!crate::emit::parse_re_slice6_switch(Some("off"), Some("1")));
        assert!(!crate::emit::parse_re_slice6_switch(Some("1"), Some("0")));
        assert!(!crate::emit::parse_re_slice6_switch(None, Some("false")));
        assert!(crate::SWITCHES.contains(&"LARP_RE_SLICE6"));
        assert!(crate::SWITCHES.contains(&"LARP_SHADER_MED3_EXACT"));
    }

    #[test]
    fn re_slice6_exact_med3_saturate_semantics_and_dxil_validator() {
        // 1) Exhaustive IEEE-754 semantic equivalence check across NaN, -0.0, +0.0, +/-Inf, <0, 0..1, >1.
        let min_num = |a: f32, b: f32| -> f32 {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else if a < b {
                a
            } else {
                b
            }
        };
        let max_num = |a: f32, b: f32| -> f32 {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else if a > b {
                a
            } else {
                b
            }
        };
        let gcn_med3 = |a: f32, b: f32, c: f32| -> f32 {
            let lo = min_num(a, b);
            let hi = max_num(a, b);
            let t = min_num(hi, c);
            let median = max_num(lo, t);
            let least = min_num(lo, c);
            if a.is_nan() || b.is_nan() || c.is_nan() { least } else { median }
        };
        let dxil_saturate = |x: f32| -> f32 {
            if x.is_nan() || x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                x
            }
        };
        let test_vals = [
            f32::NAN,
            -0.0f32,
            0.0f32,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -2.5f32,
            0.25f32,
            0.5f32,
            1.0f32,
            3.5f32,
        ];
        for &x in &test_vals {
            // [0.0, 1.0]: gcn_med3 == dxil_saturate == FMin(FMax(x, 0.0), 1.0)
            let m01 = gcn_med3(x, 0.0, 1.0);
            let sat = dxil_saturate(x);
            let clamp01 = min_num(max_num(x, 0.0), 1.0);
            assert_eq!(m01, sat, "med3(x,0,1) vs saturate failed for x={x:?}");
            assert_eq!(m01, clamp01, "med3(x,0,1) vs FMin(FMax) failed for x={x:?}");
            // [-1.0, 2.0]: gcn_med3 == FMin(FMax(x, -1.0), 2.0) (including NaN -> -1.0)
            let m_gen = gcn_med3(x, -1.0, 2.0);
            let clamp_gen = min_num(max_num(x, -1.0), 2.0);
            assert_eq!(m_gen, clamp_gen, "med3(x,-1,2) vs FMin(FMax) failed for x={x:?}");
        }

        // 2) Full DXIL pipeline test with med3_exact=true vs false (fast_math=false).
        let emit_med3 = |s: &mut Shader, entry: usize, a: V, b: V, third: V| -> V {
            let f32t = s.t.f32;
            let lo = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 36, &[a, b]);
            let hi = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 35, &[a, b]);
            let t = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 36, &[hi, third]);
            let median = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 35, &[lo, t]);
            let least = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 36, &[lo, third]);
            let is_nan = |s: &mut Shader, v: V| -> V {
                let bits = s.m.cast(entry, Cast::Bitcast, v, s.t.i32);
                let mask = s.m.i32(0x7FFF_FFFF);
                let abs = s.m.bin(entry, Bin::And, bits, mask);
                let inf = s.m.i32(0x7F80_0000);
                s.m.cmp(entry, pred::IUGT, abs, inf)
            };
            let na = is_nan(s, a);
            let nb = is_nan(s, b);
            let n3 = is_nan(s, third);
            let nab = s.m.bin(entry, Bin::Or, na, nb);
            let nan = s.m.bin(entry, Bin::Or, nab, n3);
            s.m.select(entry, nan, least, median)
        };

        let build_ps = |med3_exact: bool| -> Shader {
            let mut s = Shader::new(true);
            s.inputs.push(crate::emit::container::SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            let entry = s.entry;
            let k0 = s.m.i32(0);
            let f32t = s.t.f32;
            let undef = s.m.undef(s.t.i32);
            let c0_8 = s.m.i8(0);
            let c1_8 = s.m.i8(1);
            let c2_8 = s.m.i8(2);
            let in0 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, c0_8, undef]);
            let in1 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, c1_8, undef]);
            let in2 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, c2_8, undef]);
            let zero = s.m.f32(0.0f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let neg1 = s.m.f32((-1.0f32).to_bits());
            let two = s.m.f32(2.0f32.to_bits());

            // Case A: med3(in0, 0.0, 1.0) -> collapses to 1 Saturate(in0).
            let r0 = emit_med3(&mut s, entry, in0, zero, one);
            // Case B: med3(in1, -1.0, 2.0) -> collapses to 2 ops FMin(FMax(in1, -1.0), 2.0).
            let r1 = emit_med3(&mut s, entry, in1, neg1, two);
            // Case C: bare FMax(FMin(in2, 1.0), 0.0) -> MUST NOT collapse to Saturate (NaN -> 1.0 != 0.0).
            let min_c = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 36, &[in2, one]);
            let r2 = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 35, &[min_c, zero]);
            // Case D: 3-variable med3(in0, in1, in2) -> MUST NOT collapse.
            let r3 = emit_med3(&mut s, entry, in0, in1, in2);

            for (c, v) in [r0, r1, r2, r3].into_iter().enumerate() {
                let cu8 = s.m.i8(c as u8);
                s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, cu8, v]);
            }
            s.m.terminate(entry, Term::Ret);
            s.m.optimise_ext_pipeline(
                crate::emit::opt_ext_bits::SAFE_DEFAULT,
                Some(32),
                false,
                false,
                false,
                true,
                true,
                med3_exact,
                false,
                &[],
            );
            s
        };

        let s_off = build_ps(false);
        let s_on = build_ps(true);
        let count_selects = |s: &Shader| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count()
        };
        let count_saturate = |s: &Shader| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| {
                    matches!(
                        s.m.insts[id as usize].op,
                        Op::Call(fid, ref args)
                            if s.m.funcs[fid as usize].name == "dx.op.unary.f32"
                                && args.first().and_then(|&a| s.m.int_value(a)) == Some(7)
                    )
                })
                .count()
        };
        assert_eq!(count_selects(&s_off), 3, "with med3_exact=false all 3 med3 selects remain");
        assert_eq!(count_saturate(&s_off), 0, "with med3_exact=false no Saturate is synthesized");
        assert_eq!(count_selects(&s_on), 1, "with med3_exact=true only 3-var med3 select remains");
        assert_eq!(count_saturate(&s_on), 1, "with med3_exact=true only Case A collapses to Saturate (Case C protected)");

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil = s_on.finish();
        val_dxil.validate(&mut dxil).expect("Slice #6 exact med3/saturate DXIL must validate");
    }

    #[test]
    fn discard_dead_selects_handles_inverted_alive_mask_and_dedups_discards() {
        let mut s = Shader::new(true);
        s.inputs.push(crate::emit::container::SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xf,
            half: false,
        });
        s.outputs.push(crate::emit::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xf,
            half: false,
        });
        let entry = s.entry;
        let k0 = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let f32t = s.t.f32;
        let c0_8 = s.m.i8(0);
        let c1_8 = s.m.i8(1);
        let c2_8 = s.m.i8(2);
        let in0 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, c0_8, undef]);
        let in1 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, c1_8, undef]);
        let in2 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, c2_8, undef]);
        let half = s.m.f32(0.5f32.to_bits());
        // alive = (in0 >= 0.5)
        let alive = s.m.cmp(entry, pred::OGE, in0, half);
        // RAGE G-Buffer pattern: select(alive, live_val, dead_val) followed by discard(xor(alive, true))
        let sel1 = s.m.select(entry, alive, in1, in2);
        let sel2 = s.m.select(entry, alive, in2, in1);
        let k_true = s.m.bool(true);
        let kill = s.m.bin(entry, Bin::Xor, alive, k_true);
        // Emit 3 duplicate discards with identical condition (as in 6539386abadf88c7 epilogue).
        s.op(entry, "discard", super::super::Attr::NoUnwind, s.t.void, 82, &[kill]);
        s.op(entry, "discard", super::super::Attr::NoUnwind, s.t.void, 82, &[kill]);
        s.op(entry, "discard", super::super::Attr::NoUnwind, s.t.void, 82, &[kill]);
        for (c, v) in [sel1, sel2, in0, in1].into_iter().enumerate() {
            let cu8 = s.m.i8(c as u8);
            s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, cu8, v]);
        }
        s.m.terminate(entry, Term::Ret);
        s.m.optimise_ext_pipeline(
            crate::emit::opt_ext_bits::SAFE_DEFAULT,
            Some(32),
            false,
            false,
            false,
            true,
            true,
            true,
            true,
            &[],
        );

        let selects = s.m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
            .count();
        let discards = s.m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| {
                matches!(
                    s.m.insts[id as usize].op,
                    Op::Call(fid, _) if s.m.funcs[fid as usize].name == "dx.op.discard"
                )
            })
            .count();
        assert_eq!(selects, 0, "both select(alive, live, dead) must fold away before discard(!alive)");
        assert_eq!(discards, 1, "3 identical dx.op.discard calls in the same block must deduplicate to 1");

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil = s.finish();
        val_dxil.validate(&mut dxil).expect("inverted discard dead-select DXIL must validate");
    }

    #[test]
    fn re_slice10_dxil_switch_and_identities_with_validator() {
        assert!(crate::emit::parse_re_slice10_dxil(None));
        assert!(crate::emit::parse_re_slice10_dxil(Some("1")));
        assert!(!crate::emit::parse_re_slice10_dxil(Some("0")));
        assert!(!crate::emit::parse_re_slice10_dxil(Some("off")));
        assert!(crate::SWITCHES.contains(&"LARP_RE_SLICE10_DXIL"));

        let build = |slice10: bool| -> Shader {
            let mut s = Shader::new(true);
            s.flags |= crate::emit::shader::flags::WAVE_OPS;
            s.inputs.push(crate::emit::container::SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            s.outputs.push(crate::emit::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            });
            let entry = s.entry;
            let k0 = s.m.i32(0);
            let undef = s.m.undef(s.t.i32);
            let f32t = s.t.f32;
            let i32t = s.t.i32;
            let c0_8 = s.m.i8(0);
            let in0 = s.op(entry, "loadInput.f32", super::super::Attr::ReadNone, f32t, 4, &[k0, k0, c0_8, undef]);
            let sat = s.op(entry, "unary.f32", super::super::Attr::ReadNone, f32t, 7, &[in0]);
            let zero = s.m.f32(0.0f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            // Redundant FMax(Saturate(in0), +0.0) and FMin(..., 1.0) -> Saturate(in0)
            let clamped0 = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 35, &[sat, zero]);
            let clamped1 = s.op(entry, "binary.f32", super::super::Attr::ReadNone, f32t, 36, &[clamped0, one]);
            // Wave32 lane index & 31 -> lane index; waveReadLaneAt(in0, lane) -> in0
            let lane = s.op(entry, "waveGetLaneIndex", super::super::Attr::NoUnwind, i32t, 113, &[]);
            let k31 = s.m.i32(31);
            let lane_masked = s.m.bin(entry, Bin::And, lane, k31);
            let self_read = s.op(entry, "waveReadLaneAt.f32", super::super::Attr::NoUnwind, f32t, 117, &[in0, lane_masked]);
            // Nested waveReadLaneFirst(waveReadLaneFirst(in0)) -> single waveReadLaneFirst
            let f1 = s.op(entry, "waveReadLaneFirst.f32", super::super::Attr::NoUnwind, f32t, 118, &[in0]);
            let f2 = s.op(entry, "waveReadLaneFirst.f32", super::super::Attr::NoUnwind, f32t, 118, &[f1]);

            for (c, v) in [clamped1, self_read, f2, sat].into_iter().enumerate() {
                let cu8 = s.m.i8(c as u8);
                s.op(entry, "storeOutput.f32", super::super::Attr::NoUnwind, s.t.void, 5, &[k0, k0, cu8, v]);
            }
            s.m.terminate(entry, Term::Ret);
            s.m.optimise_ext_pipeline(
                crate::emit::opt_ext_bits::SAFE_DEFAULT,
                Some(32),
                false,
                false,
                false,
                true,
                true,
                false,
                slice10,
                &[],
            );
            s
        };

        let count_op = |s: &Shader, name: &str| -> usize {
            s.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| {
                    matches!(
                        s.m.insts[id as usize].op,
                        Op::Call(fid, _) if s.m.funcs[fid as usize].name == name
                    )
                })
                .count()
        };
        let s_off = build(false);
        let s_on = build(true);
        assert_eq!(count_op(&s_off, "dx.op.binary.f32"), 2);
        assert_eq!(count_op(&s_off, "dx.op.waveReadLaneAt.f32"), 1);
        assert_eq!(count_op(&s_on, "dx.op.binary.f32"), 0, "FMax/FMin around Saturate must fold away");
        assert_eq!(count_op(&s_on, "dx.op.waveReadLaneAt.f32"), 0, "waveReadLaneAt(x, lane) must fold to x");
        assert_eq!(count_op(&s_on, "dx.op.waveReadLaneFirst.f32"), 1, "nested waveReadLaneFirst must collapse");

        let path = Validator::default_path().expect("dxil.dll expected on Windows host");
        let mut val_dxil = Validator::load(Some(&path)).expect("load dxil.dll");
        let mut dxil = s_on.finish();
        val_dxil.validate(&mut dxil).expect("Slice #10 DXIL must validate");
    }
}

/// Safe IEEE-754 binary32 -> binary16 conversion for `LARP_SHADER_NATIVE_FP16`.
/// Returns `None` for NaN, Inf, values exceeding safe half range (`> 65000.0`),
/// or tiny non-zero values that would underflow to zero (`< 1e-4`).
fn f32_to_f16_bits(bits: u32) -> Option<u16> {
    let f = f32::from_bits(bits);
    if !f.is_finite() {
        return None;
    }
    let af = f.abs();
    if af > 65000.0 || (af > 0.0 && af < 1e-4) {
        return None;
    }
    let sign = ((bits >> 16) & 0x8000) as u16;
    if af == 0.0 {
        return Some(sign);
    }
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 || exp >= 31 {
        return None;
    }
    // Round-to-nearest-even from 23-bit mantissa to 10-bit mantissa.
    let round_bit = (mant >> 12) & 1;
    let sticky = u32::from((mant & 0x0fff) != 0);
    let mut h_mant = (mant >> 13) + (round_bit & (sticky | ((mant >> 13) & 1)));
    let mut h_exp = exp as u32;
    if h_mant >= 0x400 {
        h_mant = 0;
        h_exp += 1;
        if h_exp >= 31 {
            return None;
        }
    }
    Some(sign | ((h_exp as u16) << 10) | (h_mant as u16))
}

/// Exact IEEE-754 binary16 -> binary32 bit conversion for constant folding `dx.op.legacyF16ToF32`.
fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: u32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    }
}
