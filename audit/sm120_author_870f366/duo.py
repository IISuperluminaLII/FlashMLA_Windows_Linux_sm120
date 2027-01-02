"""Load the two independent WSL extensions with the same Python interface.

The baseline .so is used with the model's existing settings. The private build
gets no tuning variables. All tests run in one Python process and one stream.
"""
import os, importlib.util
from pathlib import Path
import torch, flash_mla.flash_mla_interface as fi
auto=fi.flash_mla_cuda
assert getattr(auto,"__sm120_native_stats__",False)
source=Path(os.environ["ORIGINAL_MLA"])
shared=next((source/'flash_mla').glob('cuda_sm120.*so'))
spec=importlib.util.spec_from_file_location('original.cuda_sm120',str(shared))
installed=importlib.util.module_from_spec(spec)
spec.loader.exec_module(installed)
assert auto!=installed and not hasattr(installed,"__sm120_native_stats__")
print('CONTROL',installed.__file__,'AUTO',auto.__file__)
keys=['FWD_MMA_CFG','BWD_MMA_CFG','FWD_MMA','BWD_MMA','VARLEN_GRID']
def settings(name):
    old=name in ('old','repeat')
    for key,val in zip(keys,['11','9','1','1','1']):
        k='FLASH_MLA_SM120_'+key
        if old:os.environ[k]=val
        else:os.environ.pop(k,None)
    fi.flash_mla_cuda=installed if old else auto
settings('old')
