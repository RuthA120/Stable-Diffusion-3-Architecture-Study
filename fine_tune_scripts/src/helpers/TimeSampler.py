import torch



# [Option A] Resolution-dependent timestep shift (SD3 paper, Section 5.3.2, Eq. 23)
#   t_shifted = alpha * t / (1 + (alpha - 1) * t)
# alpha = sqrt(m / n), where m and n are the pixel counts of the new and the
# original resolution. Going from 256x256 pretraining to 512x512 is 4x the pixels,
# so alpha = sqrt(4) = 2. alpha = 1 returns t unchanged (the original behavior).
# The map is monotonic and keeps 0 -> 0 and 1 -> 1. It only pushes every t toward
# the noisier end, where the model decides global layout.
def shift_timesteps(t, alpha=1.0):
    if alpha == 1.0:
        return t
    return (alpha * t) / (1 + (alpha - 1) * t)



class TimeSampler:
    # [Option A] New argument: shift (alpha). Default 1.0 keeps the original sampler
    # exactly, so the control run and old checkpoints behave as before.
    def __init__(self, weighted=True, m=0.0, s=1.0, shift=1.0):
        self.weighted = weighted
        self.m = m
        self.s = s
        self.shift = shift

    def __call__(self, n):
        return self.sample(n)

    def sample(self, n):
        if self.weighted:
            # Sample n time points from a normal distribution
            u = torch.randn(n) * self.s + self.m

            # Map the samples to the range [0, 1] using the logistic function
            t = torch.sigmoid(u)
        else:
            t = torch.rand(n)

        # [Option A] Apply the resolution-dependent shift after the logit-normal
        # (or uniform) sample. With shift=2.0, the median training t moves
        # from 0.50 to 0.67, so the model practices noisier timesteps more often.
        return shift_timesteps(t, self.shift)
