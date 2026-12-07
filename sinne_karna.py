"""
Sinnespassets kärnor (P12, 0460).

`sasong_kernel` är säsongsgrinden i `Population._i_parningssasong` för
alla djur på en gång. Den räknar med `math.cos` och `math.exp`, som i numba
är C-bibliotekets, liksom i CPython; numpys `np.cos` och `np.exp` över en
array kan gå genom SIMD-vägar som skiljer i sista biten, och grinden är en
tröskel.
"""
import math

from numba import njit


@njit(cache=True)
def sasong_kernel(ok, k, bp, frac, ut):
    """
    `ut[i]` = `ok[i]` och säsongsgrinden öppen för djur `i`: skärpan `k`
    (`pheno.breed_sync`), den realiserade fasen `bp` (`_breed_phase_real`)
    och årets fas `frac`, samma uttryck i samma ordning som
    `Population._i_parningssasong`.
    """
    for i in range(ok.shape[0]):
        if not ok[i]:
            ut[i] = False
        elif k[i] <= 1e-6:
            ut[i] = True
        else:
            d = 2.0 * math.pi * (frac - 0.25 - bp[i])
            ut[i] = math.exp(k[i] * (math.cos(d) - 1.0)) >= 0.5
