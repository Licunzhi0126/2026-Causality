"""Register the result renderers supported by both command-line entry points."""


def renderers():
    from .default import render

    return {"default": render}
