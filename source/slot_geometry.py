"""Effective geometry of the single x9ram DeepSeek text slot."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SlotGeometry:
    context: int = 131072
    ubatch: int = 1024
    text_only: bool = False

    def __post_init__(self):
        if type(self.context) is not int or not 1 <= self.context <= 1048576:
            raise ValueError("context must be in 1..1048576 for this GGUF")
        if self.context % 256:
            effective = (self.context + 255) // 256 * 256
            raise ValueError(
                f"this backend pads the slot to 256 positions; select the exact geometry {effective}"
            )
        if type(self.ubatch) is not int or not 1 <= self.ubatch <= self.batch:
            raise ValueError("ubatch must fit in the logical batch and the context")

    @property
    def batch(self):
        return min(1024, self.context)

    def apply(self, config):
        command = config["command"]
        for flag, value in (("-c", self.context), ("-b", self.batch), ("-ub", self.ubatch)):
            command[command.index(flag) + 1] = str(value)
        if self.text_only:
            for flag, width in (
                ("--mmproj", 2),
                ("--mmproj-offload", 1),
                ("--image-max-tokens", 2),
            ):
                if flag in command:
                    i = command.index(flag)
                    del command[i : i + width]
        config["context"] = self.context

    def describe(self):
        return {
            "context": self.context,
            "batch": self.batch,
            "ubatch": self.ubatch,
            "text_only": self.text_only,
        }

    def identity(self):
        # Old default stores hashed the deployed profile (which already fixes both
        # batch sizes) and the context. Preserve that exact fingerprint on reopen.
        result = {"context": self.context}
        if self != SlotGeometry():
            result["batch_geometry"] = self.describe()
        return result

    def store(self, workspace):
        if self == SlotGeometry():
            return workspace / "user-store"
        return workspace / (
            f"store-c{self.context}-u{self.ubatch}" + ("-text" if self.text_only else "")
        )
