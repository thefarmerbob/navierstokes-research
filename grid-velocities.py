import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

m = 3  
n = 3 
delta_x = 1
delta_y = 1

p = np.zeros((m, n))

p[0, 0] = 2
p[0, 1] = 3
p[0, 2] = 3
num_unknowns = (m-1) * n

A = lil_matrix((num_unknowns, num_unknowns))
b = np.zeros(num_unknowns)


def to_1d_index(i, j):
    return (i-1) * n + j

def to_2d_index(idx):
    i = idx // n + 1
    j = idx % n
    return i, j

for i in range(1, m):  # all rows except top row (row 0)
    for j in range(n):  # all columns
        eq_idx = to_1d_index(i, j)
        
        coeff_center = -2.0/delta_y**2 - 2.0/delta_x**2
        A[eq_idx, eq_idx] = coeff_center 

        if i+1 < m:
            neighbor_idx = to_1d_index(i+1, j)
            A[eq_idx, neighbor_idx] = 1.0/delta_y**2
        else:
            pass
            
        if i-1 >= 1:
            neighbor_idx = to_1d_index(i-1, j)
            A[eq_idx, neighbor_idx] = 1.0/delta_y**2
        else:
            b[eq_idx] -= p[0, j] / delta_y**2
            

        if j == n-1:
            neighbor_idx = to_1d_index(i, 0)
        else:
            neighbor_idx = to_1d_index(i, j+1)
        A[eq_idx, neighbor_idx] = 1.0/delta_x**2

        if j == 0:
            neighbor_idx = to_1d_index(i, n-1)
        else:
            neighbor_idx = to_1d_index(i, j-1)
        A[eq_idx, neighbor_idx] = 1.0/delta_x**2

x = spsolve(A.tocsr(), b)
print("Matrix A:")
print(A.toarray())
print(f"Right-hand side vector b: {b}")
print()


for idx in range(num_unknowns):
    i, j = to_2d_index(idx)
    p[i, j] = x[idx]

print("Solved pressure field (∇²p = 0):")
print(p)