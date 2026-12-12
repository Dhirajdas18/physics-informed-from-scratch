# Teach a net physics

A small neural network learns the motion of a damped spring from 10 early measurements. Trained on
data alone it has no idea what happens next. Put the spring's equation into the loss and it can
predict where it has never seen data. This repo builds that up from scratch, then looks for where
the trick breaks, whether published fixes repair it, and when an ordinary solver is simply better.

## Features

- [ ] 1. The spring, its exact solution, and a data-only net
- [ ] 2. Physics in the loss
- [ ] 3. Where it breaks
- [ ] 4. Published fixes
- [ ] 5. Learning unknown constants
- [ ] 6. A PDE: Burgers' equation
- [ ] 7. When it is worth it
