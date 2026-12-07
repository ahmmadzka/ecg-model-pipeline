from common import *
from functools import lru_cache
resolve=canonical
@lru_cache(maxsize=1)
def _load():return read(CACHE/'TRAINING_RECIPE.json')
def recipe(value):
 canonical(value)
 return _load()
