import os

# transformers 5 otherwise downloads replacement layers ("kernels") from the Hugging Face Hub and
# runs them.  They are not pinned to a revision, so results would depend on the day of the run.
os.environ["USE_HUB_KERNELS"] = "NO"
