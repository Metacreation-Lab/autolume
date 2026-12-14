"""Combining the layers of two StyleGAN2 generators into one.

Every synthesis block works at one channel width, and its first layer (conv0)
reads the output of the block below. Layers picked from two models therefore
only fit together when they agree on the width of every block they touch.
"""

import re

from architectures import custom_stylegan2

_BLOCK_LAYER = re.compile(r"(?:^|\.)b(\d+)\.(\w+)")

MODELS = ("A", "B")


class MixError(Exception):
    pass


class LayerMixer:
    """Decides which layer selections of two generators can be built.

    A selection is a list with one entry per layer: "A", "B" or "X" (left out).
    """

    def __init__(self, names1, names2, channels1, channels2):
        size = max(len(names1), len(names2))
        self.names = {
            "A": list(names1) + [""] * (size - len(names1)),
            "B": list(names2) + [""] * (size - len(names2)),
        }
        self.channels = {"A": dict(channels1), "B": dict(channels2)}

    def _needs(self, model, index):
        match = _BLOCK_LAYER.search(self.names[model][index])
        if match is None:
            return {}
        res, layer = int(match.group(1)), match.group(2)
        channels = self.channels[model]
        touched = [res, res // 2] if layer == "conv0" else [res]
        return {r: channels[r] for r in touched if r in channels}

    def _demands(self, selection):
        demands = {}
        for index, model in enumerate(selection):
            if model in MODELS and self.names[model][index]:
                for res, width in self._needs(model, index).items():
                    demands.setdefault(res, {}).setdefault(width, set()).add(index)
        return demands

    def widths(self, selection):
        return {res: next(iter(by_width)) for res, by_width in self._demands(selection).items()}

    def conflicts(self, selection):
        return {res for res, by_width in self._demands(selection).items() if len(by_width) > 1}

    def resolution(self, model, index):
        match = _BLOCK_LAYER.search(self.names[model][index])
        return int(match.group(1)) if match else None

    def switch(self, selection, indices, model):
        """Give the layers at `indices` to `model`, taking along the layers that
        would otherwise no longer fit. Returns (selection, None), or (None, reason)
        when `model` lacks a layer that would have to come along."""
        new = list(selection)
        moved = set()
        for index in indices:
            if self.names[model][index]:
                new[index] = model
                moved.add(index)
        while True:
            changed = False
            for res, by_width in self._demands(new).items():
                anchor = [width for width, members in by_width.items() if members & moved]
                if len(by_width) < 2 or not anchor:
                    continue
                for width, members in by_width.items():
                    if width == anchor[0]:
                        continue
                    for index in sorted(members):
                        if not self.names[model][index]:
                            other = "B" if model == "A" else "A"
                            above = self.resolution(other, index)
                            return None, (
                                f"Does not fit the {above} x {above} layers of the other model: "
                                f"{res} x {res} is {anchor[0]} channels wide here and they need {width}.\n"
                                f"Remove the higher resolutions (X) first.")
                        new[index] = model
                        moved.add(index)
                        changed = True
            if not changed:
                return new, None

    def assign(self, selection, index, model):
        """Give one layer to `model` without touching any other layer."""
        new = list(selection)
        new[index] = model
        added = self.conflicts(new) - self.conflicts(selection)
        if added:
            res = min(added)
            wide = sorted(self._demands(new)[res])
            return None, (
                f"The models differ in width at {res} x {res} ({wide[0]} and {wide[-1]} channels), "
                f"so these layers must come from the same model.\n"
                f"Use the resolution row to switch them together.")
        return new, None

    def restore(self, selection, restored):
        """Accept a restored selection only if it adds no clash."""
        if self.conflicts(restored) - self.conflicts(selection):
            return None, ("The removed resolutions do not fit the current selection.\n"
                          "Switch this resolution to the other model first.")
        return list(restored), None

    def default(self):
        """Model 1, then the extra layers of a larger model 2. Where the widths
        diverge, model 2 takes over from the first resolution that differs."""
        count = {model: sum(1 for name in names if name) for model, names in self.names.items()}
        selection = ["A"] * count["A"] + ["B"] * max(count["B"] - count["A"], 0)
        clashes = self.conflicts(selection)
        if clashes:
            first = min(clashes)
            indices = [i for i, entry in enumerate(selection)
                       if entry == "A" and (self.resolution("A", i) or 0) >= first]
            repaired, _ = self.switch(selection, indices, "B")
            if repaired is not None:
                selection = repaired
        return selection


def build_mixed_generator(generators, mixer, selection):
    """Build the generator described by `selection` from {"A": G1, "B": G2}."""
    active = [i for i, entry in enumerate(selection) if entry in MODELS and mixer.names[entry][i]]
    if not active:
        raise MixError("No layers are selected.")
    clashes = mixer.conflicts(selection)
    if clashes:
        res = min(clashes)
        raise MixError(f"The selected layers do not fit together at {res} x {res}.")

    img_resolution = mixer.resolution(selection[active[-1]], active[-1])
    if img_resolution is None:
        raise MixError("The selected layers are not StyleGAN2 layers.")
    widths = mixer.widths(selection)
    channels = {}
    res = 4
    while res <= img_resolution:
        if res not in widths:
            raise MixError(f"No layers are selected at {res} x {res}.")
        channels[res] = widths[res]
        res *= 2

    # The mapping network follows the model that provides the first layer: same depth and
    # conditioning, and all of its state, including the truncation centre (w_avg). Its
    # settings go through the constructor because loading a pickle rebuilds the generator
    # from them.
    mapping_source = generators[selection[active[0]]]
    mapping_kwargs = dict(getattr(mapping_source, "init_kwargs", {}).get("mapping_kwargs", {}))
    mapping_kwargs["num_layers"] = mapping_source.mapping.num_layers
    mixed = custom_stylegan2.Generator(z_dim=mapping_source.z_dim, w_dim=mapping_source.w_dim,
                                       c_dim=mapping_source.c_dim,
                                       img_channels=generators["A"].img_channels, img_resolution=img_resolution,
                                       mapping_kwargs=mapping_kwargs,
                                       synthesis_kwargs={"channels_dict": channels})

    weights = {"mapping." + name: tensor for name, tensor in mapping_source.mapping.state_dict().items()}
    provider = {}
    source_state = {model: generator.state_dict() for model, generator in generators.items()}
    for index in active:
        model = selection[index]
        name = mixer.names[model][index]
        weights[name] = source_state[model][name]
        provider[name] = model
    # Buffers such as the constant noise follow the model their layer's weight came from.
    for name, _ in mixed.synthesis.named_buffers(prefix="synthesis"):
        model = provider.get(name.rsplit(".", 1)[0] + ".weight")
        if model is not None and name in source_state[model]:
            buffer = source_state[model][name]
            if buffer.shape == mixed.state_dict()[name].shape:
                weights[name] = buffer

    state = mixed.state_dict()
    unfit = [name for name, tensor in weights.items()
             if name not in state or state[name].shape != tensor.shape]
    if unfit:
        raise MixError(f"These models cannot be combined this way: {unfit[0]} does not fit"
                       + (f" (and {len(unfit) - 1} more)." if len(unfit) > 1 else "."))
    state.update(weights)
    mixed.load_state_dict(state)
    return mixed
