| System | test cmAP | test cmAP (341 Perch spp) | Jharkhand | birds | frogs | mammals | precision | recall | F1 | empty-clip false alarms | CSR vs LF-1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Perch alone (raw logits) | 0.581 | 0.581 | 0.418 | 0.610 | 0.346 | 0.414 | 0.78 | 0.31 | 0.443 | 6% | -0.354 |
| Head A alone | 0.397 | 0.398 | 0.289 | 0.398 | 0.491 | 0.322 | 0.55 | 0.42 | 0.477 | 27% | -0.204 |
| LF-1 (current system) | 0.597 | 0.609 | 0.422 | 0.626 | 0.497 | 0.439 | 0.79 | 0.49 | 0.607 | 17% | +0.000 |
| Left branch, learnable refit (NONE) | 0.602 | 0.614 | 0.426 | 0.632 | 0.495 | 0.441 | 0.77 | 0.50 | 0.608 | 17% | +0.053 |
| Left branch, simple mean of z-logits | 0.600 | 0.611 | 0.417 | 0.624 | 0.500 | 0.501 | 0.77 | 0.46 | 0.573 | 16% | +0.059 |
| Left branch + BirdNET, learnable (fallback) | 0.609 | 0.621 | 0.467 | 0.640 | 0.496 | 0.452 | 0.78 | 0.53 | 0.631 | 16% | -0.004 |
| [human_timing] right branch only (per-call max) | 0.650 | 0.650 | 0.481 | 0.686 | 0.342 | 0.466 | 0.81 | 0.34 | 0.477 | 4% | -0.354 |
| [human_timing] two branches, simple mean (S1) | 0.638 | 0.651 | 0.454 | 0.670 | 0.487 | 0.516 | 0.78 | 0.43 | 0.550 | 14% | +0.051 |
| [human_timing] two branches, simple max (S2) | 0.638 | 0.652 | 0.461 | 0.673 | 0.487 | 0.485 | 0.80 | 0.45 | 0.579 | 14% | +0.057 |
| [human_timing] two branches + BirdNET, simple mean (S3) | 0.656 | 0.670 | 0.474 | 0.692 | 0.487 | 0.516 | 0.78 | 0.43 | 0.553 | 15% | +0.064 |
| [human_timing] two branches, learnable (L1) | 0.667 | 0.682 | 0.469 | 0.705 | 0.491 | 0.494 | 0.80 | 0.59 | 0.677 | 17% | +0.049 |
| [human_timing] two branches + BirdNET, learnable (L3) | 0.666 | 0.681 | 0.498 | 0.706 | 0.489 | 0.489 | 0.79 | 0.58 | 0.673 | 17% | -0.009 |
| [crnn] right branch only (per-call max) | 0.572 | 0.572 | 0.399 | 0.602 | 0.342 | 0.410 | 0.82 | 0.30 | 0.436 | 5% | -0.354 |
| [crnn] two branches, simple mean (S1) | 0.608 | 0.620 | 0.426 | 0.638 | 0.495 | 0.468 | 0.78 | 0.40 | 0.526 | 14% | +0.052 |
| [crnn] two branches, simple max (S2) | 0.582 | 0.593 | 0.416 | 0.608 | 0.486 | 0.446 | 0.79 | 0.41 | 0.535 | 14% | +0.047 |
| [crnn] two branches + BirdNET, simple mean (S3) | 0.625 | 0.637 | 0.445 | 0.658 | 0.495 | 0.468 | 0.78 | 0.40 | 0.530 | 14% | +0.077 |
| [crnn] two branches, learnable (L1) | 0.605 | 0.617 | 0.423 | 0.636 | 0.493 | 0.440 | 0.79 | 0.49 | 0.607 | 15% | +0.051 |
| [crnn] two branches + BirdNET, learnable (L3) | 0.626 | 0.639 | 0.458 | 0.661 | 0.494 | 0.443 | 0.79 | 0.51 | 0.618 | 15% | +0.068 |
| [yolo] right branch only (per-call max) | 0.540 | 0.540 | 0.370 | 0.563 | 0.342 | 0.453 | 0.79 | 0.26 | 0.394 | 4% | -0.354 |
| [yolo] two branches, simple mean (S1) | 0.597 | 0.609 | 0.418 | 0.623 | 0.488 | 0.511 | 0.76 | 0.39 | 0.512 | 14% | +0.050 |
| [yolo] two branches, simple max (S2) | 0.596 | 0.608 | 0.409 | 0.624 | 0.486 | 0.478 | 0.74 | 0.39 | 0.511 | 16% | +0.056 |
| [yolo] two branches + BirdNET, simple mean (S3) | 0.620 | 0.633 | 0.445 | 0.650 | 0.488 | 0.511 | 0.77 | 0.40 | 0.528 | 14% | +0.074 |
| [yolo] two branches, learnable (L1) | 0.597 | 0.609 | 0.415 | 0.625 | 0.494 | 0.452 | 0.78 | 0.48 | 0.594 | 15% | +0.056 |
| [yolo] two branches + BirdNET, learnable (L3) | 0.622 | 0.635 | 0.451 | 0.656 | 0.494 | 0.445 | 0.79 | 0.50 | 0.615 | 14% | +0.068 |
