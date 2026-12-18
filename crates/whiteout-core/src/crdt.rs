use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::codec::UplinkPacket;

/// Compact deterministic 16-bit idempotency key: (team_id << 8) | seq_num.
#[inline]
pub fn obs_key(team_id: u8, seq_num: u8) -> u16 {
    ((team_id as u16) << 8) | (seq_num as u16)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InsertOutcome {
    Inserted,
    DuplicateIgnored,
    RetractedIgnored,
}

/// Two-Phase Set (2P-Set) CRDT for idempotent acoustic/relay deduplication
/// plus operator rollback of misreported sectors.
/// Join-semilattice merge is commutative, associative, and idempotent.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ObservationLog {
    pub added: BTreeMap<u16, UplinkPacket>,
    pub retracted: BTreeSet<u16>,
}

impl ObservationLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, pkt: UplinkPacket) -> InsertOutcome {
        let key = obs_key(pkt.team_id, pkt.seq_num);
        if self.retracted.contains(&key) {
            return InsertOutcome::RetractedIgnored;
        }
        if self.added.contains_key(&key) {
            return InsertOutcome::DuplicateIgnored;
        }
        self.added.insert(key, pkt);
        InsertOutcome::Inserted
    }

    /// Tombstone a misreported observation so deterministic replay removes its effect cleanly.
    pub fn retract(&mut self, team_id: u8, seq_num: u8) -> bool {
        let key = obs_key(team_id, seq_num);
        self.retracted.insert(key)
    }

    /// Commutative, associative, idempotent CRDT state merge (split-brain valley sync).
    pub fn merge(&mut self, other: &ObservationLog) {
        for (&k, &v) in &other.added {
            self.added.entry(k).or_insert(v);
        }
        for &k in &other.retracted {
            self.retracted.insert(k);
        }
    }

    /// Deterministically sorted active observations for exact out-of-order Bayesian replay.
    pub fn active_observations(&self) -> Vec<UplinkPacket> {
        let mut out: Vec<UplinkPacket> = self
            .added
            .iter()
            .filter(|(k, _)| !self.retracted.contains(k))
            .map(|(_, &pkt)| pkt)
            .collect();
        out.sort_by_key(|p| (p.mission_min, p.team_id, p.seq_num));
        out
    }

    pub fn active_count(&self) -> usize {
        self.added
            .keys()
            .filter(|k| !self.retracted.contains(k))
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{OperationalBox, PacketType};

    fn make_obs(team_id: u8, seq_num: u8, mission_min: u16) -> UplinkPacket {
        let bbox = OperationalBox::kedarkantha();
        UplinkPacket {
            pkt_type: PacketType::NegSweep,
            team_id,
            seq_num,
            lat: bbox.center_lat,
            lon: bbox.center_lon,
            radius_m: 300,
            pod: 0.5,
            visibility_m: 40,
            temp_c: -12,
            mission_min,
            flags: 0,
        }
    }

    #[test]
    fn deduplicates_echoes_and_supports_rollback() {
        let mut log = ObservationLog::new();
        let obs1 = make_obs(2, 5, 60);
        let obs2 = make_obs(3, 1, 30); // Arrived late out-of-order!

        assert_eq!(log.insert(obs1), InsertOutcome::Inserted);
        assert_eq!(log.insert(obs1), InsertOutcome::DuplicateIgnored); // Acoustic echo / relay
        assert_eq!(log.insert(obs2), InsertOutcome::Inserted);

        // Active observations must be sorted chronologically despite late arrival
        let active = log.active_observations();
        assert_eq!(active.len(), 2);
        assert_eq!(active[0].mission_min, 30);
        assert_eq!(active[1].mission_min, 60);

        // Retract misreported obs1 -> cannot be re-inserted by stale relay
        assert!(log.retract(2, 5));
        assert_eq!(log.insert(obs1), InsertOutcome::RetractedIgnored);
        assert_eq!(log.active_count(), 1);
    }

    #[test]
    fn split_brain_merge_is_commutative_and_idempotent() {
        let mut phone_a = ObservationLog::new();
        let mut phone_b = ObservationLog::new();

        phone_a.insert(make_obs(1, 1, 20));
        phone_a.insert(make_obs(1, 2, 50));
        phone_b.insert(make_obs(2, 1, 35));
        phone_b.insert(make_obs(1, 1, 20)); // Shared packet
        phone_b.retract(1, 2);

        let mut ab = phone_a.clone();
        ab.merge(&phone_b);
        let mut ba = phone_b.clone();
        ba.merge(&phone_a);

        assert_eq!(ab, ba);
        let snap = ab.clone();
        ab.merge(&phone_b);
        assert_eq!(ab, snap);
        assert_eq!(ab.active_count(), 2);
    }
}
