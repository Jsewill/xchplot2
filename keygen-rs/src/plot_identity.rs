//! PoS2 1.0 plot keys, identities and memo layout for testnet11.
//! Keep the format-specific rules here. Neither the group schedule nor
//! the address prefix determines which key format a saved plot uses.

use chia_bls::{PublicKey, SecretKey};
use sha2::{Digest, Sha256};

pub(super) const PUBLIC_KEY_BYTES: usize = 48;
pub(super) const CONTRACT_BYTES: usize = 32;
const MASTER_BYTES: usize = 32;
const KEY_BYTES: usize = PUBLIC_KEY_BYTES + MASTER_BYTES;

fn master_sk_to_local_sk(master: &SecretKey) -> SecretKey {
    // Mirrors chia-blockchain's chia/wallet/derive_keys.py::master_sk_to_local_sk,
    // which is the hardened path m/12381/8444/3/0. chia-bls has hardened wallet
    // and pool helpers but not this specific "local" (plot-key) path, so
    // inline the four derive_hardened steps.
    master
        .derive_hardened(12381)
        .derive_hardened(8444)
        .derive_hardened(3)
        .derive_hardened(0)
}

fn generate_taproot_sk(local_pk: &PublicKey, farmer_pk: &PublicKey) -> SecretKey {
    // V2 taproot: SHA256((local_pk + farmer_pk) || farmer_pk).
    // chia-blockchain PR #21500 deliberately omits the standalone local key.
    let sum = local_pk + farmer_pk;
    let mut msg = Vec::with_capacity(48 * 2);
    msg.extend_from_slice(&sum.to_bytes());
    msg.extend_from_slice(&farmer_pk.to_bytes());

    let mut hasher = Sha256::new();
    hasher.update(&msg);
    let seed: [u8; 32] = hasher.finalize().into();
    SecretKey::from_seed(&seed)
}

pub(super) fn plot_public_key(master: &SecretKey, farmer_pk: &PublicKey) -> PublicKey {
    // Every V2 plot includes taproot, including pool-public-key plots.
    let local_pk = master_sk_to_local_sk(master).public_key();
    let taproot_pk = generate_taproot_sk(&local_pk, farmer_pk).public_key();
    local_pk + farmer_pk + &taproot_pk
}

// Harvester inventory supplies the serialized plot key directly. Reuse the
// same encoding as generation and recovery without needing a secret key.
pub(super) fn group_id(strength: u8, plot_pk: &[u8; PUBLIC_KEY_BYTES], pool: &[u8]) -> [u8; 32] {
    let mut id = Sha256::new();
    id.update([strength]);
    id.update(plot_pk);
    id.update(pool);
    id.finalize().into()
}

pub(super) fn member_id(group: &[u8; 32], index: u16, collection: u8) -> [u8; 32] {
    let mut id = Sha256::new();
    id.update(group);
    // Chia streamable integers are big-endian, unlike the subseed counter.
    id.update(index.to_be_bytes());
    id.update([collection]);
    id.finalize().into()
}

pub(super) const fn memo_size(pool_size: usize) -> usize {
    pool_size + KEY_BYTES
}

pub(super) fn derive_group(
    seed: &[u8],
    farmer: &PublicKey,
    pool: &[u8],
    strength: u8,
) -> ([u8; 32], [u8; memo_size(PUBLIC_KEY_BYTES)]) {
    let master = SecretKey::from_seed(seed);
    let mut memo = [0; memo_size(PUBLIC_KEY_BYTES)];
    let (route, keys) = memo[..memo_size(pool.len())].split_at_mut(pool.len());
    route.copy_from_slice(pool);
    let (farmer_bytes, master_bytes) = keys.split_at_mut(PUBLIC_KEY_BYTES);
    farmer_bytes.copy_from_slice(&farmer.to_bytes());
    master_bytes.copy_from_slice(&master.to_bytes());
    let id = group_id(strength, &plot_public_key(&master, farmer).to_bytes(), pool);
    (id, memo)
}

pub(super) fn valid_memo_size(len: usize) -> bool {
    len == memo_size(CONTRACT_BYTES) || len == memo_size(PUBLIC_KEY_BYTES)
}

pub(super) fn matches_memo(memo: &[u8], strength: u8, group: &[u8; 32]) -> bool {
    if !valid_memo_size(memo.len()) {
        return false;
    }
    let (pool, keys) = memo.split_at(memo.len() - KEY_BYTES);
    if pool.len() == PUBLIC_KEY_BYTES && PublicKey::from_bytes(pool.try_into().unwrap()).is_err() {
        return false;
    }
    let (farmer, master) = keys.split_at(PUBLIC_KEY_BYTES);
    let Ok(farmer) = PublicKey::from_bytes(farmer.try_into().unwrap()) else {
        return false;
    };
    let Ok(master) = SecretKey::from_bytes(master.try_into().unwrap()) else {
        return false;
    };
    group_id(
        strength,
        &plot_public_key(&master, &farmer).to_bytes(),
        pool,
    ) == *group
}
