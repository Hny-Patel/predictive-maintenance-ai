# Data Card

## Sources

### 1. NASA IMS Bearing Dataset
- **Provider**: NASA Prognostics Center of Excellence, Center for Intelligent Maintenance Systems (University of Cincinnati).
- **License**: Public domain (NASA Open Data).
- **URL**: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- **Description**: Three run-to-failure tests, four Rexnord ZA-2115 bearings per shaft, 20 kHz sampling, 1-second vibration snapshots every 10 minutes.
- **Failure modes**:
  - Test 1: inner race + roller defects (bearings 3, 4)
  - Test 2: outer race defect (bearing 1)
  - Test 3: outer race defect (bearing 3)

### 2. NASA C-MAPSS Turbofan Degradation
- **Provider**: NASA Prognostics Center of Excellence.
- **License**: Public domain.
- **URL**: https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6
- **Description**: Four sub-datasets (FD001–FD004), 21 sensor channels, run-to-failure trajectories for 100–260 engines under varied operating conditions and fault modes. Used as a proxy for compressor degradation curves.

## Schema (post-ingestion, 1 Hz aligned)

| Column           | Type     | Unit     | Notes                              |
|------------------|----------|----------|------------------------------------|
| timestamp        | datetime | UTC      | Index                              |
| asset_id         | string   | -        | e.g. `IMS_T2_B1`, `CMAPSS_FD002_E17` |
| vib_rms          | float32  | g        | Rolling RMS over 1 s               |
| vib_kurtosis     | float32  | -        |                                    |
| vib_crest        | float32  | -        |                                    |
| bearing_temp     | float32  | °C       | Synthesized from C-MAPSS T24       |
| flow             | float32  | kg/s     | C-MAPSS Wf                         |
| pressure         | float32  | psi      | C-MAPSS P30                        |
| shaft_speed_rpm  | float32  | rpm      |                                    |
| failure_within_24h | int8   | {0, 1}   | Label, derived from RUL ≤ 24 h     |
| failure_within_72h | int8   | {0, 1}   | Label                              |

## Provenance & labeling
Failure timestamps come from the documented run-to-failure end times in:
- Lee, J. et al., "IMS Bearing Data Set," NASA Ames Prognostics Data Repository.
- Saxena, A. & Goebel, K., "C-MAPSS Data Set," NASA Ames Prognostics Data Repository.

`scripts/generate_failure_labels.py` materializes the label columns; the rules are unit-tested.

## Splits
- **Train**: IMS Test 1 + C-MAPSS FD001 + FD003.
- **Validation**: IMS Test 3 + C-MAPSS FD004 (10% of trajectories).
- **Test (held-out)**: IMS Test 2 + C-MAPSS FD002.

Splits are by *asset trajectory*, never by random row, to prevent leakage.

## Known issues
- IMS Test 1 contains a sensor saturation spike around file 2003.10.27 around bearing 3 — handled by Hampel filter.
- C-MAPSS lacks vibration; spectral features are zeroed for those assets and the model learns to rely on temperature/pressure for them.
