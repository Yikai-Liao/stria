// SPDX-License-Identifier: BSD-2-Clause
//! Integration and differential tests for `stria` SIMD hash tables, `OrderedMap`, and `InternTable`.

use core::hash::{Hash, Hasher};
use std::collections::HashMap;
use stria::{FlatMap, FlatSet, InternTable, OrderedMap, OrderedSet, hash_u64_pair};

#[test]
fn intern_table_deduplicates_external_arena_nodes() {
    let mut arena: Vec<(u64, u64)> = Vec::new();
    let mut intern = InternTable::with_capacity(128);

    for round in 0..3 {
        for i in 0..500u64 {
            let node = (i, i.wrapping_mul(17));
            let h = hash_u64_pair(node.0, node.1);
            let id = intern.intern_in(
                &mut arena,
                h,
                |a, idx| a[idx as usize] == node,
                |a| {
                    let next = a.len() as u32;
                    a.push(node);
                    next
                },
                |a, idx| {
                    let existing = a[idx as usize];
                    hash_u64_pair(existing.0, existing.1)
                },
            );
            assert_eq!(id as u64, i, "round {round}");
        }
    }
    assert_eq!(arena.len(), 500);
    assert_eq!(intern.len(), 500);
}

#[test]
fn flat_map_tombstone_free_churn_matches_std_hashmap_oracle() {
    let mut actual = FlatMap::new();
    let mut oracle = HashMap::new();

    for i in 0..2_000u64 {
        let k = format!("sym_{i}");
        assert_eq!(actual.insert(k.clone(), i), oracle.insert(k, i));
    }
    // Delete 75% to exercise OverflowFilter self-healing and zero-tombstone reuse
    for i in (0..2_000u64).filter(|x| x % 4 != 0) {
        let k = format!("sym_{i}");
        assert_eq!(actual.remove(k.as_str()), oracle.remove(k.as_str()));
    }
    // Re-insert another wave without table bloat
    for i in 2_000..4_000u64 {
        let k = format!("sym_{i}");
        assert_eq!(actual.insert(k.clone(), i * 3), oracle.insert(k, i * 3));
    }
    assert_eq!(actual.len(), oracle.len());
    for (k, v) in &oracle {
        assert_eq!(actual.get(k.as_str()), Some(v));
    }

    let mut set = FlatSet::new();
    assert!(set.insert(42u32));
    assert!(!set.insert(42u32));
    assert!(set.contains(&42u32));
    assert!(set.remove(&42u32));
    assert!(!set.contains(&42u32));
}

#[test]
fn ordered_map_preserves_insertion_order_and_version_tag_invariants() {
    let mut map = OrderedMap::new();
    assert_eq!(map.version_tag(), 0);
    assert!(map.is_empty());

    // Empty clear must not bump version_tag
    map.clear();
    assert_eq!(map.version_tag(), 0);

    assert_eq!(map.insert(String::from("alpha"), 10u64), None);
    assert_eq!(map.version_tag(), 1);
    assert_eq!(map.insert(String::from("beta"), 20u64), None);
    assert_eq!(map.version_tag(), 2);
    assert_eq!(map.insert(String::from("gamma"), 30u64), None);
    assert_eq!(map.version_tag(), 3);
    assert_eq!(map.insert(String::from("delta"), 40u64), None);
    assert_eq!(map.version_tag(), 4);

    // Overwriting an existing key in place must preserve order and NOT bump version_tag
    assert_eq!(map.insert(String::from("beta"), 200u64), Some(20u64));
    assert_eq!(map.version_tag(), 4);

    // Mutating through get_mut must also preserve order and NOT bump version_tag
    *map.get_mut("gamma").expect("gamma present") += 3;
    assert_eq!(map.version_tag(), 4);

    let expected_order = [
        (String::from("alpha"), 10u64),
        (String::from("beta"), 200u64),
        (String::from("gamma"), 33u64),
        (String::from("delta"), 40u64),
    ];
    assert_eq!(map.as_slice(), &expected_order);
    let iter_pairs: Vec<(&str, u64)> = map.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    assert_eq!(
        iter_pairs,
        vec![("alpha", 10), ("beta", 200), ("gamma", 33), ("delta", 40)]
    );
    assert_eq!(map.find_index("gamma"), Some(2));
    assert_eq!(map.get_index(2), Some((&String::from("gamma"), &33u64)));

    // Missing remove must not bump version_tag
    assert_eq!(map.remove("nonexistent"), None);
    assert_eq!(map.version_tag(), 4);

    // Removing an interior key preserves relative insertion order and bumps version_tag
    assert_eq!(map.remove("beta"), Some(200u64));
    assert_eq!(map.version_tag(), 5);
    assert_eq!(
        map.as_slice(),
        &[
            (String::from("alpha"), 10u64),
            (String::from("gamma"), 33u64),
            (String::from("delta"), 40u64),
        ]
    );
    assert_eq!(map.find_index("alpha"), Some(0));
    assert_eq!(map.find_index("beta"), None);
    assert_eq!(map.find_index("gamma"), Some(1));
    assert_eq!(map.find_index("delta"), Some(2));

    // Re-inserting a deleted key appends at the end and bumps version_tag
    assert_eq!(map.insert(String::from("beta"), 999u64), None);
    assert_eq!(map.version_tag(), 6);
    assert_eq!(
        map.as_slice(),
        &[
            (String::from("alpha"), 10u64),
            (String::from("gamma"), 33u64),
            (String::from("delta"), 40u64),
            (String::from("beta"), 999u64),
        ]
    );

    // Non-empty clear bumps version_tag once
    map.clear();
    assert!(map.is_empty());
    assert_eq!(map.version_tag(), 7);
}

#[test]
fn ordered_map_large_growth_and_delete_churn_matches_sequence_oracle() {
    let mut actual = OrderedMap::new();
    let mut oracle: Vec<(String, u64)> = Vec::new();
    let mut expected_ver = 0u64;

    // 1. Grow from 0 across multiple power-of-2 64B IndexedGroup expansions
    for i in 0..3_000u64 {
        let k = format!("key_{i:04}");
        let v = i.wrapping_mul(31);
        assert_eq!(actual.insert(k.clone(), v), None);
        oracle.push((k, v));
        expected_ver += 1;
        assert_eq!(actual.version_tag(), expected_ver);
    }
    assert_eq!(actual.as_slice(), oracle.as_slice());

    // 2. Overwrite every 3rd key in place: version_tag and order must stay identical
    for i in (0..3_000u64).step_by(3) {
        let k = format!("key_{i:04}");
        let new_v = i.wrapping_mul(97) + 1;
        let prev = actual.insert(k.clone(), new_v);
        let pos = oracle.iter().position(|(ok, _)| ok == &k).unwrap();
        let expected_prev = core::mem::replace(&mut oracle[pos].1, new_v);
        assert_eq!(prev, Some(expected_prev));
        assert_eq!(actual.version_tag(), expected_ver);
    }
    assert_eq!(actual.as_slice(), oracle.as_slice());

    // 3. Remove front, interior, and tail entries while verifying order preservation
    for i in (0..3_000u64).filter(|x| x % 2 == 0 || x % 5 == 0) {
        let k = format!("key_{i:04}");
        let removed = actual.remove(k.as_str());
        let pos = oracle.iter().position(|(ok, _)| ok == &k).unwrap();
        let (_, expected_v) = oracle.remove(pos);
        assert_eq!(removed, Some(expected_v));
        expected_ver += 1;
        assert_eq!(actual.version_tag(), expected_ver);
    }
    assert_eq!(actual.as_slice(), oracle.as_slice());

    // 4. Re-insert fresh and previously removed keys to trigger further growth after churn
    for i in 2_500..4_500u64 {
        let k = format!("key_{i:04}");
        let v = i ^ 0x55aa;
        if let Some(pos) = oracle.iter().position(|(ok, _)| ok == &k) {
            let old = core::mem::replace(&mut oracle[pos].1, v);
            assert_eq!(actual.insert(k, v), Some(old));
            assert_eq!(actual.version_tag(), expected_ver);
        } else {
            oracle.push((k.clone(), v));
            assert_eq!(actual.insert(k, v), None);
            expected_ver += 1;
            assert_eq!(actual.version_tag(), expected_ver);
        }
    }

    assert_eq!(actual.len(), oracle.len());
    assert_eq!(actual.as_slice(), oracle.as_slice());
    for (idx, (k, v)) in oracle.iter().enumerate() {
        assert_eq!(actual.find_index(k.as_str()), Some(idx));
        assert_eq!(actual.get(k.as_str()), Some(v));
    }
}

#[test]
fn ordered_set_and_adversarial_collision_saturation_soundness() {
    let mut set = OrderedSet::with_capacity(8);
    assert_eq!(set.version_tag(), 0);
    for word in ["stria", "simd", "ordered", "intern"] {
        assert!(set.insert(String::from(word)));
    }
    assert_eq!(set.version_tag(), 4);
    assert!(!set.insert(String::from("simd")));
    assert_eq!(set.version_tag(), 4);
    assert!(set.remove("simd"));
    assert_eq!(set.version_tag(), 5);
    assert_eq!(
        set.as_slice(),
        &[
            String::from("stria"),
            String::from("ordered"),
            String::from("intern")
        ]
    );
    assert!(set.contains("ordered"));
    assert!(!set.contains("simd"));

    // Adversarial equal-hash keys forcing 4-bit OverflowFilter saturation (15) across groups
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct CollidingKey(u32);
    impl Hash for CollidingKey {
        fn hash<H: Hasher>(&self, state: &mut H) {
            state.write_u64(0xdead_beef_cafe_babe);
        }
    }

    let mut adv = OrderedMap::with_capacity(20);
    for id in 0..22u32 {
        assert_eq!(adv.insert(CollidingKey(id), id * 10), None);
    }
    // Miss lookup under saturated overflow counters must terminate cleanly with None
    assert_eq!(adv.get(&CollidingKey(999)), None);
    for id in (0..22u32).step_by(2) {
        assert_eq!(adv.remove(&CollidingKey(id)), Some(id * 10));
    }
    let remaining: Vec<(u32, u32)> = adv.iter().map(|(k, v)| (k.0, *v)).collect();
    let expected: Vec<(u32, u32)> = (0..22u32)
        .filter(|x| x % 2 == 1)
        .map(|x| (x, x * 10))
        .collect();
    assert_eq!(remaining, expected);
}
