"""Loop-latent data pipeline: episode-level split, window guard, 4:6 mixer,
latent cache, normalization stats. Pure python + numpy, no torch dependency
so it runs on the VM and on Kaggle/T4 alike."""
from .split import Episode, split_episodes, make_windows, assert_window_within_episode, CrossEpisodeWindowError
from .mixer import RatioMixer
from .cache import LatentCache, PlaceholderEncoder, EncoderInterface
from .stats import NormStats, save_checkpoint_meta, load_checkpoint_meta

__all__ = [
    "Episode", "split_episodes", "make_windows",
    "assert_window_within_episode", "CrossEpisodeWindowError",
    "RatioMixer", "LatentCache", "PlaceholderEncoder", "EncoderInterface",
    "NormStats", "save_checkpoint_meta", "load_checkpoint_meta",
]
