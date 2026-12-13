# CaptureIQ3D 0.1.0 Release Acceptance

Version: 0.1.0

## Release evidence

| Gate | Status | Evidence |
|---|---|---|
| Source distribution | PASS | Source archive and SHA-256 manifest |
| Automated tests | PASS | 416 passed, 1 environment-dependent skip |
| Security and functional smoke | PASS | 31 security/functional tests passed |
| Windows install and launch | PASS | Isolated Windows venv install and CLI launch |
| Real photograph workflow | PASS | 12-frame CC0 Nantah Memorial sequence |
| Synthetic workflow | PASS | Generated demo and benchmark datasets |
| Public repository privacy | PASS | Curated history; no private/internal records |

## Scope limitation

The real-data validation measures feature extraction, matching,
geometric verification, graph connectivity, subset selection and exports.
It does not establish successful SfM/MVS reconstruction or camera-pose
accuracy.
