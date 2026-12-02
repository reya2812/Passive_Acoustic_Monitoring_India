| System | test cmAP | test cmAP (341 Perch spp) | Jharkhand | birds | frogs | mammals | precision | recall | F1 | empty-clip false alarms | CSR vs LF-1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Perch alone (raw logits) | 0.581 | 0.581 | 0.418 | 0.610 | 0.346 | 0.414 | 0.78 | 0.31 | 0.443 | 6% | -0.354 |
| Head A alone | 0.397 | 0.398 | 0.289 | 0.398 | 0.491 | 0.322 | 0.55 | 0.42 | 0.477 | 27% | -0.204 |
| LF-1 (current system) | 0.597 | 0.609 | 0.422 | 0.626 | 0.497 | 0.439 | 0.79 | 0.49 | 0.607 | 17% | +0.000 |
| Left branch, learnable refit (NONE) | 0.602 | 0.614 | 0.426 | 0.632 | 0.495 | 0.441 | 0.77 | 0.50 | 0.608 | 17% | +0.053 |
| Left branch, simple mean of z-logits | 0.600 | 0.611 | 0.417 | 0.624 | 0.500 | 0.501 | 0.77 | 0.46 | 0.573 | 16% | +0.059 |
| Left branch + BirdNET, learnable (fallback) | 0.609 | 0.621 | 0.467 | 0.640 | 0.496 | 0.452 | 0.78 | 0.53 | 0.631 | 16% | -0.004 |
| [union] right branch only (per-call max) | 0.584 | 0.584 | 0.395 | 0.615 | 0.343 | 0.423 | 0.82 | 0.29 | 0.430 | 4% | -0.354 |
| [union] two branches, simple mean (S1) | 0.600 | 0.612 | 0.419 | 0.628 | 0.493 | 0.477 | 0.77 | 0.38 | 0.513 | 14% | +0.063 |
| [union] two branches, simple max (S2) | 0.580 | 0.590 | 0.415 | 0.606 | 0.486 | 0.447 | 0.76 | 0.37 | 0.500 | 14% | +0.053 |
| [union] two branches + BirdNET, simple mean (S3) | 0.622 | 0.635 | 0.443 | 0.655 | 0.493 | 0.477 | 0.77 | 0.39 | 0.522 | 14% | +0.070 |
| [union] two branches, learnable (L1) | 0.598 | 0.609 | 0.417 | 0.626 | 0.495 | 0.450 | 0.79 | 0.48 | 0.594 | 15% | -0.003 |
| [union] two branches + BirdNET, learnable (L3) | 0.617 | 0.630 | 0.453 | 0.650 | 0.495 | 0.440 | 0.78 | 0.52 | 0.620 | 17% | -0.011 |
