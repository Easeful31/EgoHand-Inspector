# EgoHand Inspector | Research/Engineering Project Portfolio

**Project status:** replace these placeholders only with verified results from actual experiments.

## 1. Problem statement

A camera-moving egocentric hand reconstruction pipeline may fail due to missed detections, depth/scale uncertainty, camera-pose error, occlusion, or temporal inconsistency. Distinguishing these failure modes is necessary before improving a model or converting human motion into robot training signals.

## 2. System and boundaries

RGB video → WiLoR hand reconstruction + VGGT camera/scene cues → frozen quality-aware StableHand inference → world-coordinate two-hand trajectory → independent trajectory QA and evaluation.

Spell out separately what comes from published work and what is your own engineering contribution. **Do not call the whole pipeline your original model.** Do not infer focal length or scale from GT.

## 3. New engineering contribution (complete after verifying)

- Implemented a common world-space 21-joint export schema, timestamp/validity checks, reproducible metrics, paired baseline comparison and automatic review-candidate mining.
- Candidate failure window 1: [real sample ID, video times, measured observation, plausible cause vs confirmed cause].
- Candidate failure window 2: [...].
- Candidate failure window 3: [...].
- Controlled intervention or ablation: [method, unchanged experimental conditions, split, quantitative outcome].

## 4. Quantitative results (actual data only)

| Dataset / clip | Method | Detection coverage | World MPJPE (mm) | Wrist error (mm) | Matched frame count |
|---|---|---:|---:|---:|---:|
| [fill] | WiLoR baseline | | | | |
| [fill] | Frozen StableHand | | | | |

Use common frames and explain any metric differences from official paper protocol.

## 5. Reproduction and evidence

- Environment: [OS, GPU, Python, Torch, CUDA, dependency versions]
- Inputs: [allowed-to-share dataset/recording description, calibration source, timestamp scheme]
- Scripts/commands: [commands used]
- Visualizations: [GitHub link, 60–90s real data video link]
- Data/license constraints: [license and redacted materials]

## 6. Failure analysis and limitations

- [what failed and how you know]
- [why a naive solution did not work / what was ruled out]
- [unresolved questions and future investigation]

## 7. Your personal contribution

Separate things personally implemented from upstream code, company code, and other contributors' work. Never assert an unverified accuracy improvement.
