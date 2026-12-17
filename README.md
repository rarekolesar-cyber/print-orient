# print-orient

[![tests](https://github.com/rarekolesar-cyber/print-orient/actions/workflows/tests.yml/badge.svg)](https://github.com/rarekolesar-cyber/print-orient/actions/workflows/tests.yml)

Suggest how to place a model on the build plate with little support. Reads and writes STL and 3MF, and needs only numpy.

```
$ print-orient part.stl
$ print-orient part.stl -o part_oriented.3mf
$ print-orient part.3mf --angle 50 --count 5 --pick 2 -o part_oriented.stl
```

For every suggestion it prints the direction that points up, support volume, overhang area, height and contact with the plate. The chosen one is saved centred and resting at Z = 0.

## How it works

It tries the six axes, the largest flat faces and 120 directions spread evenly over a sphere. Orientations that rest on a flat face come first, then those with the least support, then the lowest.

## Install

Python 3.10 or newer. From a copy of this repository:

```
pip install .
```

## Limits

* Support volume is a rough estimate. Overhangs are projected down to the plate, even when part of the model is in between. Use it to compare orientations, not to predict material use.
* It does not look at strength, surface quality or bridging.
* Very large meshes are slow, because every triangle is checked in every orientation.

## Tests

```
pip install -e ".[test]"
pytest
```

## License

MIT, see [LICENSE](LICENSE). Made by Rare Kolesar, https://rarekolesar.com/en/
