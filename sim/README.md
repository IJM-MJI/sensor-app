# Sim chip reader (v16)

**Page:** https://ijm-mji.github.io/sensor-app/sim/

A separate reader for the Sim printed droplet/flame chips. It is not the manuscript app at the
repository root and does not change it.

1. Reference: about 10 photographs of the dry chip (RH 20 %, H<sub>2</sub> 0 %), one per second.
   The middle one locates the ink regions; the mean of all is the reference colour.
2. Measurement: photographs of the same chip from the same position. The page reports relative
   humidity (40-80 %) and H<sub>2</sub> (0-4 %) with the probability of each level.

The reader (`py/`) runs in the browser with [Pyodide](https://pyodide.org); photographs stay on
the device. `py/dual_sensor/` holds unchanged copies of five modules of the manuscript package.
Leave-one-test-chip-out accuracy of v16: humidity 0.876, H<sub>2</sub> 0.828 (with a 10-photo reference).
