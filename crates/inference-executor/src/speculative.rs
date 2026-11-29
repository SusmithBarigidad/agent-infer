use rand::Rng;
use serde::{Deserialize, Serialize};

/// Outcome of verifying `K` speculative draft tokens against target model probabilities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativeResult {
    /// Accepted draft tokens (`0..=draft_tokens.len()`) plus 1 bonus/corrected token.
    pub accepted_tokens: Vec<u32>,
    /// Number of draft tokens accepted before first rejection.
    pub num_drafts_accepted: usize,
    /// Number of KV-cache token positions to roll back from the target cache.
    pub kv_rollback_tokens: usize,
}

/// Pure-Rust speculative decoding verifier (greedy exact match & Leviathan et al. rejection sampling).
pub struct SpeculativeDecoder;

impl SpeculativeDecoder {
    /// Greedy exact-match verification: accepts prefix while `argmax(target_logits[i]) == draft_tokens[i]`,
    /// then appends the first mismatch (or bonus) target argmax token.
    pub fn verify_greedy(
        draft_tokens: &[u32],
        target_logits: &[Vec<f32>],
    ) -> SpeculativeResult {
        assert_eq!(
            target_logits.len(),
            draft_tokens.len() + 1,
            "target_logits must have draft_len + 1 positions (for bonus token)"
        );
        let mut accepted = Vec::with_capacity(draft_tokens.len() + 1);
        let mut num_accepted = 0usize;

        for (i, &draft_tok) in draft_tokens.iter().enumerate() {
            let target_tok = argmax(&target_logits[i]);
            if target_tok == draft_tok {
                accepted.push(draft_tok);
                num_accepted += 1;
            } else {
                accepted.push(target_tok);
                return SpeculativeResult {
                    accepted_tokens: accepted,
                    num_drafts_accepted: num_accepted,
                    kv_rollback_tokens: draft_tokens.len() - num_accepted,
                };
            }
        }
        // All draft tokens accepted: append bonus token from the final position.
        accepted.push(argmax(&target_logits[draft_tokens.len()]));
        SpeculativeResult {
            accepted_tokens: accepted,
            num_drafts_accepted: num_accepted,
            kv_rollback_tokens: 0,
        }
    }

    /// Stochastic rejection sampling preserving exact target distribution `p(x)`.
    pub fn verify_stochastic<R: Rng>(
        draft_tokens: &[u32],
        draft_probs: &[Vec<f32>],
        target_probs: &[Vec<f32>],
        rng: &mut R,
    ) -> SpeculativeResult {
        assert_eq!(target_probs.len(), draft_tokens.len() + 1);
        assert_eq!(draft_probs.len(), draft_tokens.len());

        let mut accepted = Vec::with_capacity(draft_tokens.len() + 1);
        let mut num_accepted = 0usize;

        for (i, &draft_tok) in draft_tokens.iter().enumerate() {
            let tok_idx = draft_tok as usize;
            let p = target_probs[i].get(tok_idx).copied().unwrap_or(0.0);
            let q = draft_probs[i].get(tok_idx).copied().unwrap_or(1e-9).max(1e-9);
            let accept_prob = (p / q).min(1.0);
            if rng.random::<f32>() <= accept_prob {
                accepted.push(draft_tok);
                num_accepted += 1;
            } else {
                // Sample corrected token from normalized residual max(0, p - q).
                let mut residual: Vec<f32> = target_probs[i]
                    .iter()
                    .zip(draft_probs[i].iter())
                    .map(|(&pt, &qd)| (pt - qd).max(0.0))
                    .collect();
                let sum: f32 = residual.iter().sum();
                let corrected = if sum > 0.0 {
                    for v in &mut residual {
                        *v /= sum;
                    }
                    sample_categorical(&residual, rng)
                } else {
                    sample_categorical(&target_probs[i], rng)
                };
                accepted.push(corrected);
                return SpeculativeResult {
                    accepted_tokens: accepted,
                    num_drafts_accepted: num_accepted,
                    kv_rollback_tokens: draft_tokens.len() - num_accepted,
                };
            }
        }
        let bonus = sample_categorical(&target_probs[draft_tokens.len()], rng);
        accepted.push(bonus);
        SpeculativeResult {
            accepted_tokens: accepted,
            num_drafts_accepted: num_accepted,
            kv_rollback_tokens: 0,
        }
    }
}

#[inline]
fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx as u32)
        .unwrap_or(0)
}

fn sample_categorical<R: Rng>(probs: &[f32], rng: &mut R) -> u32 {
    let mut r = rng.random::<f32>();
    for (idx, &p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return idx as u32;
        }
    }
    probs.len().saturating_sub(1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_verification_accepts_prefix_and_rolls_back_tail() {
        let drafts = vec![1, 2, 0];
        let logits = vec![
            vec![0.1, 0.9, 0.0], // argmax 1 (accept)
            vec![0.1, 0.2, 0.8], // argmax 2 (accept)
            vec![0.1, 0.7, 0.2], // argmax 1 != 0 (reject, emit 1)
            vec![0.5, 0.4, 0.1], // bonus unused
        ];
        let res = SpeculativeDecoder::verify_greedy(&drafts, &logits);
        assert_eq!(res.accepted_tokens, vec![1, 2, 1]);
        assert_eq!(res.num_drafts_accepted, 2);
        assert_eq!(res.kv_rollback_tokens, 1);
    }
}
