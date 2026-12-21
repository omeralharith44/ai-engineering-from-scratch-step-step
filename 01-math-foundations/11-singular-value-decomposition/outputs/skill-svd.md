# Choosing an SVD approach

[Lab](../README.md) · [Comparisons](../compare.py) · [Experiments](../experiments.py)

## Choose the objective first

| Aim | Start with | Check before accepting |
|---|---|---|
| Approximate a dense matrix | Reduced direct SVD | Relative Frobenius error and actual factor bytes |
| Recover a clean signal | Several candidate truncation ranks | Error on independent reference measurements |
| Solve inconsistent equations | A least-squares routine with a documented cutoff | Residual, solution norm and sensitivity to noise |
| Explain sample variance | SVD after subtracting training column means | Squared singular values divided by the sample count minus one |
| Search a sparse document collection | Truncated SVD of term counts or TF-IDF | Neighbor relevance on unseen queries |
| Estimate unobserved ratings | Mean baseline, then an observed-entry factor model | Error on withheld interactions and ranking quality |

## Interpret the spectrum

- Rank counts independent directions. A numerical cutoff depends on scale, precision and the noise level.
- The largest singular value is the maximum stretch. Dividing it by the smallest nonzero one measures sensitivity on the retained subspace. A singular square matrix has infinite ordinary condition number.
- Cumulative energy is the retained sum of squared singular values divided by the total. A 90% energy fraction leaves about 31.62% relative Frobenius error.
- Truncation minimizes matrix error at a fixed rank. Validate important decisions separately because a small component can determine an entire label.
- Never invert a discarded scale. Inverting a small retained scale can amplify measurement noise.

## Make the representation deployable

1. Record the input shape, feature order, scaling, optional training means, chosen rank and cutoff.
2. Compare real storage including data types and any stored preprocessing parameters. Recording U, a singular-value vector and V transpose for an m by n matrix takes k(m+n+1) scalars. Folding the scales into one factor saves k entries.
3. For a matrix-vector call, apply V transpose, multiply by the scales and apply U. No full matrix reconstruction is needed. Benchmark the two smaller products on the target service.
4. Compare the retained projector or reconstructed matrix across libraries. Paired sign flips are valid. Repeated singular values can allow several equivalent bases.
5. Check a new input and verify the result against a known reference. Preserve factor order and transposition conventions when exporting to a Java service.

## Avoid misleading evidence

A smaller error against a noisy matrix can mean more noise has been copied. A filled ratings matrix treats guessed values as observed data. A clean cluster plot on artificial topics measures the data generator as well as the model. Keep the [image](compression.png), [noise](denoising.png), [ratings](ratings.png) and [text](topics.png) checks distinct.
