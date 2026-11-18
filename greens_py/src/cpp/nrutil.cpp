/* nrutil.cpp - Numerical Recipes allocation utilities for GreensV4_GPU, for the greens Python package.
Replaces upstream nrutil.cpp (same functions, same nrutil.h). Two deviations, each with its reason:
1. Every allocator stops (nrerror, which the shim turns into an exception) for a range that holds fewer than one
   element and for a byte size that does not fit in size_t. Upstream wrote past the end of its allocation for a
   matrix or tensor with zero rows (for example matrix(1, 0, 1, n)), and a count that an input file made 0 or
   negative corrupted the heap instead of being reported.
2. The element counts of the matrix and tensor allocators (nrow*ncol, nrow*ncol*ndep, ncol*ndep) are computed in
   size_t. Upstream multiplies in a `long`, which has 32 bits on Windows, so a matrix of more than 2^31 - 1
   elements (for example 46341 x 46341) wrapped around and was allocated too small.
Everything else, including the row and column counts being `long` as in the header, is upstream's text. */
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#define NR_END 1
#define FREE_ARG char*

void nrerror(const char error_text[50]) //modified 2018 for compatability with VS 2017
/* Numerical Recipes standard error handler */
{
	fprintf(stderr, "Numerical Recipes run_time error... \n");
	fprintf(stderr, "%s\n", error_text);
	fprintf(stderr, "... now exiting to system ... \n");
	exit(1);
}

static size_t nr_count(long lo, long hi, const char *where)
/* number of elements in the subscript range [lo..hi]; stops if there is none or the count does not fit a long */
{
	long long n = (long long)hi - lo + 1;
	if (n < 1 || n > 2147483647LL) nrerror(where);
	return (size_t)n;
}

static size_t nr_bytes(size_t a, size_t b, size_t size, const char *where)
/* bytes of a*b + NR_END elements of the given size; stops if the product does not fit in size_t */
{
	if (b != 0 && a > SIZE_MAX / b) nrerror(where);
	if (a * b > SIZE_MAX / size - NR_END) nrerror(where);
	return (a * b + NR_END) * size;
}

float *vector(long nl, long nh)
/* allocate a float vector with subscript range v[nl..nh] */
{
	float *v;
	v = (float *)malloc(nr_bytes(nr_count(nl, nh, "bad range in vector()"), 1, sizeof(float), "size overflow in vector()"));
	if (!v) nrerror("allocation failure in vector()");
	return v - nl + NR_END;
}

int *ivector(long nl, long nh)
/* allocate an int vector with subscript range v[nl..nh] */
{
	int *v;
	v = (int *)malloc(nr_bytes(nr_count(nl, nh, "bad range in ivector()"), 1, sizeof(int), "size overflow in ivector()"));
	if (!v) nrerror("allocation failure in ivector()");
	return v - nl + NR_END;
}

unsigned char *cvector(long nl, long nh)
/* allocate an unsigned char vector with subscript range v[nl. .nh] */
{
	unsigned char *v;
	v = (unsigned char *)malloc(nr_bytes(nr_count(nl, nh, "bad range in cvector()"), 1, sizeof(unsigned char), "size overflow in cvector()"));
	if (!v) nrerror("allocation failure in cvector()");
	return v - nl + NR_END;
}

unsigned long *lvector(long nl, long nh)
/* allocate an unsigned long vector with subscript range v[nl. .nh] */
{
	unsigned long *v;
	v = (unsigned long *)malloc(nr_bytes(nr_count(nl, nh, "bad range in lvector()"), 1, sizeof(long), "size overflow in lvector()"));
	if (!v) nrerror("allocation failure in lvector()");
	return v - nl + NR_END;
}

double *dvector(long nl, long nh)
/* allocate a double vector with subscript range v[nl..nh] */
{
	double *v;
	v = (double *)malloc(nr_bytes(nr_count(nl, nh, "bad range in dvector()"), 1, sizeof(double), "size overflow in dvector()"));
	if (!v) nrerror("allocation failure in dvector()");
	return v - nl + NR_END;
}

float **matrix(long nrl, long nrh, long ncl, long nch)
/* allocate a float matrix with subscript range m[nrl..nrh][ncl..ncb] */
{
	long i, nrow = (long)nr_count(nrl, nrh, "bad row range in matrix()"), ncol = (long)nr_count(ncl, nch, "bad column range in matrix()");
	float **m;
	/* allocate pointers to rows */
	m = (float **)malloc(nr_bytes(nrow, 1, sizeof(float*), "size overflow in matrix()"));
	if (!m) nrerror("allocation failure 1 in matrix()");
	m += NR_END;
	m -= nrl;

	/* allocate rows and set pointers to them */
	m[nrl] = (float *)malloc(nr_bytes(nrow, ncol, sizeof(float), "size overflow in matrix()"));
	if (!m[nrl]) nrerror("allocation failure 2 in matrix()");
	m[nrl] += NR_END;
	m[nrl] -= ncl;

	for (i = nrl + 1; i <= nrh; i++) m[i] = m[i - 1] + ncol;

	/* return pointer to array of pointers to rows */
	return m;
}

double **dmatrix(long nrl, long nrh, long ncl, long nch)
/* allocate a double matrix with subscript range m[nrl. .nrh] [ncl. .nch] */
{
	long i, nrow = (long)nr_count(nrl, nrh, "bad row range in dmatrix()"), ncol = (long)nr_count(ncl, nch, "bad column range in dmatrix()");
	double **m;

	/* allocate pointers to rows */
	m = (double **)malloc(nr_bytes(nrow, 1, sizeof(double*), "size overflow in dmatrix()"));
	if (!m) nrerror("alocation failure 1 in matrix()");
	m += NR_END;
	m -= nrl;

	/* allocate rows and set pointers to them */
	m[nrl] = (double *)malloc(nr_bytes(nrow, ncol, sizeof(double), "size overflow in dmatrix()"));
	if (!m[nrl]) nrerror("allocation failure 2 in matrix()");
	m[nrl] += NR_END;
	m[nrl] -= ncl;

	for (i = nrl + 1; i <= nrh; i++) m[i] = m[i - 1] + ncol;

	/* return pointer to array of pointers to rows */
	return m;
}

int **imatrix(long nrl, long nrh, long ncl, long nch)
/* allocate a int matrix with subscript range m[nrl..nrh][ncl..nch] */
{
	long i, nrow = (long)nr_count(nrl, nrh, "bad row range in imatrix()"), ncol = (long)nr_count(ncl, nch, "bad column range in imatrix()");
	int **m;

	/* allocate pointers to rows */
	m = (int **)malloc(nr_bytes(nrow, 1, sizeof(int*), "size overflow in imatrix()"));
	if (!m) nrerror("allocation failure 1 in matrix()");
	m += NR_END;
	m -= nrl;

	/* allocate rows and set pointers to them */
	m[nrl] = (int *)malloc(nr_bytes(nrow, ncol, sizeof(int), "size overflow in imatrix()"));
	if (!m[nrl]) nrerror("allocation failure 2 in matrix()");
	m[nrl] += NR_END;
	m[nrl] -= ncl;

	for (i = nrl + 1; i <= nrh; i++) m[i] = m[i - 1] + ncol;

	/* return pointer to array of pointers to rows */
	return m;
}

float **submatrix(float **a, long oldrl, long oldrh, long oldcl, long oldch, long newrl, long newcl)
/* point a submatrix [newrl. .][newcl. .] to a[oldrl. .oldrh][oldcl. .oldch] */
{
	long i, j, nrow = (long)nr_count(oldrl, oldrh, "bad row range in submatrix()"), ncol = oldcl - newcl;
	float **m;

	/* allocate array of pointers to rows */
	m = (float **)malloc(nr_bytes(nrow, 1, sizeof(float*), "size overflow in submatrix()"));
	if (!m) nrerror("allocation failure in submatrix()");
	m += NR_END;
	m -= newrl;

	/* set pointers to rows */
	for (i = oldrl, j = newrl; i <= oldrh; i++, j++) m[j] = a[i] + ncol;

	/* return pointer to array of pointers to rows */
	return m;
}

float **convert_matrix(float *a, long nrl, long nrh, long ncl, long nch)
/* allocate a float matrix m[nrl. .nrh][ncl. .nch] that points to the matrix
declared in the standard C manner as a[nrow][ncol], where nrow=nrh-nrl+1
and ncol=nch-ncl+1. The routine should be called with the address
&a[0][0] as the first argument. */
{
	long i, j, nrow = (long)nr_count(nrl, nrh, "bad row range in convert_matrix()"), ncol = (long)nr_count(ncl, nch, "bad column range in convert_matrix()");
	float **m;

	/* allocate pointers to rows */
	m = (float **)malloc(nr_bytes(nrow, 1, sizeof(float*), "size overflow in convert_matrix()"));
	if (!m) nrerror("allocation failure in convert_matrix()");
	m += NR_END;
	m -= nrl;

	/* set pointers to rows */
	m[nrl] = a - ncl;
	for (i = 1, j = nrl + 1; i < nrow; i++, j++) m[j] = m[j - 1] + ncol;
	/* return pointer to array of pointers to rows */
	return m;
}

float ***f3tensor(long nrl, long nrh, long ncl, long nch, long ndl, long ndh)
/* allocate a float 3tensor with range t[nrl. .nrh] [ncl. .nch] [ndl. .ndh] */
{
	long i, j, nrow = (long)nr_count(nrl, nrh, "bad row range in f3tensor()"), ncol = (long)nr_count(ncl, nch, "bad column range in f3tensor()"),
		ndep = (long)nr_count(ndl, ndh, "bad depth range in f3tensor()");
	float ***t;

	/* allocate pointers to pointers to rows */
	t = (float ***)malloc(nr_bytes(nrow, 1, sizeof(float**), "size overflow in f3tensor()"));
	if (!t) nrerror("allocation failure 1 in f3tensor()");
	t += NR_END;
	t -= nrl;

	/* allocate pointers to rows and set pointers to them */
	t[nrl] = (float **)malloc(nr_bytes(nrow, ncol, sizeof(float*), "size overflow in f3tensor()"));
	if (!t[nrl]) nrerror("allocation failure 2 in f3tensor()");
	t[nrl] += NR_END;
	t[nrl] -= ncl;

	/* allocate rows and set pointers to them */
	t[nrl][ncl] = (float *)malloc(nr_bytes((size_t)nrow * ncol, ndep, sizeof(float), "size overflow in f3tensor()"));
	if (!t[nrl][ncl]) nrerror("allocation failure 3 in f3tensor()");
	t[nrl][ncl] += NR_END;
	t[nrl][ncl] -= ndl;

	for (j = ncl + 1; j <= nch; j++) t[nrl][j] = t[nrl][j - 1] + ndep;
	for (i = nrl + 1; i <= nrh; i++) {
		t[i] = t[i - 1] + ncol;
		t[i][ncl] = t[i - 1][ncl] + (size_t)ncol * ndep;
		for (j = ncl + 1; j <= nch; j++) t[i][j] = t[i][j - 1] + ndep;
	}

	/* return pointer to array of pointers to rows */
	return t;
}

int ***i3tensor(long nrl, long nrh, long ncl, long nch, long ndl, long ndh)
/* allocate a int 3tensor with range t[nrl. .nrh][ncl. .nch][ndl. .ndh] */
{
	long i, j, nrow = (long)nr_count(nrl, nrh, "bad row range in i3tensor()"), ncol = (long)nr_count(ncl, nch, "bad column range in i3tensor()"),
		ndep = (long)nr_count(ndl, ndh, "bad depth range in i3tensor()");
	int ***t;

	/* allocate pointers to pointers to rows */
	t = (int ***)malloc(nr_bytes(nrow, 1, sizeof(int**), "size overflow in i3tensor()"));
	if (!t) nrerror("allocation failure 1 in i3tensor()");
	t += NR_END;
	t -= nrl;

	/* allocate pointers to rows and set pointers to them */
	t[nrl] = (int **)malloc(nr_bytes(nrow, ncol, sizeof(int*), "size overflow in i3tensor()"));
	if (!t[nrl]) nrerror("allocation failure 2 in i3tensor()");
	t[nrl] += NR_END;
	t[nrl] -= ncl;

	/* allocate rows and set pointers to them */
	t[nrl][ncl] = (int *)malloc(nr_bytes((size_t)nrow * ncol, ndep, sizeof(int), "size overflow in i3tensor()"));
	if (!t[nrl][ncl]) nrerror("allocation failure 3 in i3tensor()");
	t[nrl][ncl] += NR_END;
	t[nrl][ncl] -= ndl;

	for (j = ncl + 1; j <= nch; j++) t[nrl][j] = t[nrl][j - 1] + ndep;
	for (i = nrl + 1; i <= nrh; i++) {
		t[i] = t[i - 1] + ncol;
		t[i][ncl] = t[i - 1][ncl] + (size_t)ncol * ndep;
		for (j = ncl + 1; j <= nch; j++) t[i][j] = t[i][j - 1] + ndep;
	}

	/* return pointer to array of pointers to rows */
	return t;
}

void free_vector(float *v, long nl, long nh)
/* free a float vector allocated with vector() */
{
	free((FREE_ARG)(v + nl - NR_END));
}

void free_ivector(int *v, long nl, long nh)
/* free an int vector allocated with ivector() */
{
	free((FREE_ARG)(v + nl - NR_END));
}

void free_cvector(unsigned char *v, long nl, long nh)
/* free an unsigned char vector allocated with cvector() */
{
	free((FREE_ARG)(v + nl - NR_END));
}

void free_lvector(unsigned long *v, long nl, long nh)
/* free an unsigned long vector allocated with lvector() */
{
	free((FREE_ARG)(v + nl - NR_END));
}

void free_dvector(double *v, long nl, long nh)
/* free a double vector allocated with dvector() */
{
	free((FREE_ARG)(v + nl - NR_END));
}

void free_matrix(float **m, long nrl, long nrh, long ncl, long nch)
/* free a float matrix allocated by matrix() */
{
	free((FREE_ARG)(m[nrl] + ncl - NR_END));
	free((FREE_ARG)(m + nrl - NR_END));
}

void free_dmatrix(double **m, long nrl, long nrh, long ncl, long nch)
/* free a double matrix allocated by dmatrix() */
{
	free((FREE_ARG)(m[nrl] + ncl - NR_END));
	free((FREE_ARG)(m + nrl - NR_END));
}

void free_imatrix(int **m, long nrl, long nrh, long ncl, long nch)
/* free an int matrix allocated by imatrix() */
{
	free((FREE_ARG)(m[nrl] + ncl - NR_END));
	free((FREE_ARG)(m + nrl - NR_END));
}

void free_submatrix(float **b, long nrl, long nrh, long ncl, long nch)
/* free a submatrix allocated by submatrix0 */
{
	free((FREE_ARG)(b + nrl - NR_END));
}

void free_convert_matrix(float **b, long nrl, long nrh, long ncl, long nch)
/* free a matrix allocated by convert_matrix() */
{
	free((FREE_ARG)(b + nrl - NR_END));
}

void free_f3tensor(float ***t, long nrl, long nrh, long ncl, long nch, long ndl, long ndh)
/* free a float f3tensor allocated by f3tensor() */
{
	free((FREE_ARG)(t[nrl][ncl] + ndl - NR_END));
	free((FREE_ARG)(t[nrl] + ncl - NR_END));
	free((FREE_ARG)(t + nrl - NR_END));
}

void free_i3tensor(int ***t, long nrl, long nrh, long ncl, long nch, long ndl, long ndh)
/* free a int i3tensor allocated by i3tensor() */
{
	free((FREE_ARG)(t[nrl][ncl] + ndl - NR_END));
	free((FREE_ARG)(t[nrl] + ncl - NR_END));
	free((FREE_ARG)(t + nrl - NR_END));
}
