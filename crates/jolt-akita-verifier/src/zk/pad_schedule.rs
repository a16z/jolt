use std::collections::{BTreeMap, VecDeque};

use jolt_zk::masking::PadLayout;

const MAX_CACHED_PAD_SCHEDULES: usize = 64;

#[derive(Default)]
pub struct PadScheduleCache {
    entries: BTreeMap<[u8; 32], (PadLayout, usize)>,
    order: VecDeque<[u8; 32]>,
}

impl PadScheduleCache {
    pub fn get(&self, key: [u8; 32]) -> Option<(PadLayout, usize)> {
        self.entries.get(&key).cloned()
    }

    pub fn insert(&mut self, key: [u8; 32], layout: PadLayout, prefix_auxiliary: usize) {
        if let Some(existing) = self.entries.get_mut(&key) {
            *existing = (layout, prefix_auxiliary);
            return;
        }
        while self.entries.len() >= MAX_CACHED_PAD_SCHEDULES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            let _ = self.entries.remove(&oldest);
        }
        self.order.push_back(key);
        let _ = self.entries.insert(key, (layout, prefix_auxiliary));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_schedule_cache_evicts_oldest_above_limit() {
        let mut cache = PadScheduleCache::default();
        let layout = PadLayout {
            num_pads: 1,
            auxiliary: 0..0,
            operand_pads: Vec::new(),
        };
        for i in 0..=MAX_CACHED_PAD_SCHEDULES {
            let mut key = [0u8; 32];
            key[..8].copy_from_slice(&(i as u64).to_le_bytes());
            cache.insert(key, layout.clone(), i);
        }
        assert_eq!(cache.entries.len(), MAX_CACHED_PAD_SCHEDULES);
        assert!(cache.get([0u8; 32]).is_none());
        let mut newest = [0u8; 32];
        newest[..8].copy_from_slice(&(MAX_CACHED_PAD_SCHEDULES as u64).to_le_bytes());
        assert_eq!(cache.get(newest), Some((layout, MAX_CACHED_PAD_SCHEDULES)));
    }
}
