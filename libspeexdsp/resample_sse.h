/* Copyright (C) 2007-2008 Jean-Marc Valin
 * Copyright (C) 2008 Thorvald Natvig
 */
/**
   @file resample_sse.h
   @brief Resampler functions (SSE version)
*/
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   - Neither the name of the Xiph.org Foundation nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <xmmintrin.h>

#if (defined(__clang__) || defined(__GNUC__)) && defined(__x86_64__)
#define SPEEX_RESAMPLE_AVX2
#include <immintrin.h>
#include <cpuid.h>

/* AVX2 is only used after checking CPUID and the OS support for the YMM state. */
static int speex_resample_has_avx2(void)
{
   static int cached = -1;
   if (cached < 0)
   {
      unsigned int a, b, c, d;
      int ok = 0;
      if (__get_cpuid(1, &a, &b, &c, &d) && (c & (1u<<27)) && (c & (1u<<28)))
      {
         unsigned int lo, hi;
         __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
         if ((lo & 6) == 6 && __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u<<5)))
            ok = 1;
      }
      cached = ok;
   }
   return cached;
}

__attribute__((target("avx2")))
static float inner_product_single_avx2(const float *a, const float *b, unsigned int len)
{
   unsigned int i;
   float ret;
   __m256 s0 = _mm256_setzero_ps();
   __m256 s1 = _mm256_setzero_ps();
   __m128 sum;
   for (i=0;i+16<=len;i+=16)
   {
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a+i), _mm256_loadu_ps(b+i)));
      s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a+i+8), _mm256_loadu_ps(b+i+8)));
   }
   if (i < len)
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a+i), _mm256_loadu_ps(b+i)));
   s0 = _mm256_add_ps(s0, s1);
   sum = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
   sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
   sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55));
   _mm_store_ss(&ret, sum);
   _mm256_zeroupper();
   return ret;
}

__attribute__((target("avx2")))
static float interpolate_product_single_avx2(const float *a, const float *b, unsigned int len, const spx_uint32_t oversample, float *frac)
{
   unsigned int i;
   float ret;
   __m256 s0 = _mm256_setzero_ps();
   __m256 s1 = _mm256_setzero_ps();
   __m128 f = _mm_loadu_ps(frac);
   __m128 sum;
   for (i=0;i<len;i+=4)
   {
      __m256 c0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load1_ps(a+i)), _mm_load1_ps(a+i+1), 1);
      __m256 t0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(b+i*oversample)), _mm_loadu_ps(b+(i+1)*oversample), 1);
      __m256 c1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load1_ps(a+i+2)), _mm_load1_ps(a+i+3), 1);
      __m256 t1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(b+(i+2)*oversample)), _mm_loadu_ps(b+(i+3)*oversample), 1);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(c0, t0));
      s1 = _mm256_add_ps(s1, _mm256_mul_ps(c1, t1));
   }
   s0 = _mm256_add_ps(s0, s1);
   sum = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
   sum = _mm_mul_ps(f, sum);
   sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
   sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55));
   _mm_store_ss(&ret, sum);
   _mm256_zeroupper();
   return ret;
}
#endif

#define OVERRIDE_INNER_PRODUCT_SINGLE
static inline float inner_product_single(const float *a, const float *b, unsigned int len)
{
   int i;
   float ret;
   __m128 sum;
   __m128 sum0 = _mm_setzero_ps();
   __m128 sum1 = _mm_setzero_ps();
#ifdef SPEEX_RESAMPLE_AVX2
   if (speex_resample_has_avx2())
      return inner_product_single_avx2(a, b, len);
#endif
   for (i=0;i<len;i+=8)
   {
      sum0 = _mm_add_ps(sum0, _mm_mul_ps(_mm_loadu_ps(a+i), _mm_loadu_ps(b+i)));
      sum1 = _mm_add_ps(sum1, _mm_mul_ps(_mm_loadu_ps(a+i+4), _mm_loadu_ps(b+i+4)));
   }
   sum = _mm_add_ps(sum0, sum1);
   sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
   sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55));
   _mm_store_ss(&ret, sum);
   return ret;
}

#define OVERRIDE_INTERPOLATE_PRODUCT_SINGLE
static inline float interpolate_product_single(const float *a, const float *b, unsigned int len, const spx_uint32_t oversample, float *frac) {
  int i;
  float ret;
  __m128 sum;
  __m128 sum0 = _mm_setzero_ps();
  __m128 sum1 = _mm_setzero_ps();
  __m128 f = _mm_loadu_ps(frac);
#ifdef SPEEX_RESAMPLE_AVX2
  if (speex_resample_has_avx2())
     return interpolate_product_single_avx2(a, b, len, oversample, frac);
#endif
  for(i=0;i<len;i+=2)
  {
    sum0 = _mm_add_ps(sum0, _mm_mul_ps(_mm_load1_ps(a+i), _mm_loadu_ps(b+i*oversample)));
    sum1 = _mm_add_ps(sum1, _mm_mul_ps(_mm_load1_ps(a+i+1), _mm_loadu_ps(b+(i+1)*oversample)));
  }
  sum = _mm_add_ps(sum0, sum1);
   sum = _mm_mul_ps(f, sum);
   sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
   sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55));
   _mm_store_ss(&ret, sum);
   return ret;
}

#ifdef USE_SSE2
#include <emmintrin.h>
#define OVERRIDE_INNER_PRODUCT_DOUBLE

static inline double inner_product_double(const float *a, const float *b, unsigned int len)
{
   int i;
   double ret;
   __m128d sum;
   __m128d sum0 = _mm_setzero_pd();
   __m128d sum1 = _mm_setzero_pd();
   __m128d sum2 = _mm_setzero_pd();
   __m128d sum3 = _mm_setzero_pd();
   __m128 t;
   for (i=0;i<len;i+=8)
   {
      t = _mm_mul_ps(_mm_loadu_ps(a+i), _mm_loadu_ps(b+i));
      sum0 = _mm_add_pd(sum0, _mm_cvtps_pd(t));
      sum1 = _mm_add_pd(sum1, _mm_cvtps_pd(_mm_movehl_ps(t, t)));

      t = _mm_mul_ps(_mm_loadu_ps(a+i+4), _mm_loadu_ps(b+i+4));
      sum2 = _mm_add_pd(sum2, _mm_cvtps_pd(t));
      sum3 = _mm_add_pd(sum3, _mm_cvtps_pd(_mm_movehl_ps(t, t)));
   }
   sum = _mm_add_pd(_mm_add_pd(sum0, sum1), _mm_add_pd(sum2, sum3));
   sum = _mm_add_sd(sum, _mm_unpackhi_pd(sum, sum));
   _mm_store_sd(&ret, sum);
   return ret;
}

#define OVERRIDE_INTERPOLATE_PRODUCT_DOUBLE
static inline double interpolate_product_double(const float *a, const float *b, unsigned int len, const spx_uint32_t oversample, float *frac) {
  int i;
  double ret;
  __m128d sum;
  __m128d sum1 = _mm_setzero_pd();
  __m128d sum2 = _mm_setzero_pd();
  __m128d sum3 = _mm_setzero_pd();
  __m128d sum4 = _mm_setzero_pd();
  __m128 f = _mm_loadu_ps(frac);
  __m128d f1 = _mm_cvtps_pd(f);
  __m128d f2 = _mm_cvtps_pd(_mm_movehl_ps(f,f));
  __m128 t;
  for(i=0;i<len;i+=2)
  {
    t = _mm_mul_ps(_mm_load1_ps(a+i), _mm_loadu_ps(b+i*oversample));
    sum1 = _mm_add_pd(sum1, _mm_cvtps_pd(t));
    sum2 = _mm_add_pd(sum2, _mm_cvtps_pd(_mm_movehl_ps(t, t)));

    t = _mm_mul_ps(_mm_load1_ps(a+i+1), _mm_loadu_ps(b+(i+1)*oversample));
    sum3 = _mm_add_pd(sum3, _mm_cvtps_pd(t));
    sum4 = _mm_add_pd(sum4, _mm_cvtps_pd(_mm_movehl_ps(t, t)));
  }
  sum1 = _mm_add_pd(sum1, sum3);
  sum2 = _mm_add_pd(sum2, sum4);
  sum1 = _mm_mul_pd(f1, sum1);
  sum2 = _mm_mul_pd(f2, sum2);
  sum = _mm_add_pd(sum1, sum2);
  sum = _mm_add_sd(sum, _mm_unpackhi_pd(sum, sum));
  _mm_store_sd(&ret, sum);
  return ret;
}

#endif
