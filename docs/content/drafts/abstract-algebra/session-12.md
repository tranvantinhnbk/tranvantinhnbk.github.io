---
title: "Part 12: The first isomorphism theorem — constructing the proof"
slug: "first-isomorphism-theorem"
summary: "Construct a map from kernel cosets to reached outputs, then prove it is well defined, operation-preserving, and bijective."
subject: "Mathematics"
section: "Abstract Algebra / Group Theory"
type: "Learning session"
status: "approved-for-implementation"
---

# Part 12: The first isomorphism theorem — constructing the proof

A homomorphism can merge many inputs into the same output. Its kernel cosets collect those inputs. The first isomorphism theorem proves that the resulting quotient group has the same group structure as the image.

**By the end:** distinguish the original map $f$ from the constructed map $\Phi$, identify the input and output of the theorem, and follow each of the four proof checks.

```interactive:first-isomorphism
```

## Input

Let $(G,\ast)$ and $(K,\circ)$ be groups with identities $e_G$ and $e_K$. Let $f:G\to K$ be a homomorphism:

$$
f(a\ast b)=f(a)\circ f(b).
$$

This holds for every $a,b\in G$.

**Definition — kernel.** The inputs mapped to the target identity:

$$
\begin{aligned}
N&=\ker(f)\\
&=\{g\in G:f(g)=e_K\}.
\end{aligned}
$$

It is a normal subgroup of $G$, so $G/N$ is a group.

**Definition — image.** The outputs actually reached:

$$
\operatorname{im}(f)=\{f(g):g\in G\}.
$$

The image is a subgroup of $K$, with operation $\circ$.

## Output

**Theorem — first isomorphism theorem.**

$$
G/N\cong\operatorname{im}(f).
$$

**Definition — isomorphism.** A bijective homomorphism: it preserves the operation, merges no distinct inputs, and reaches every element of its target group.

We must construct and prove an isomorphism between the kernel cosets and the reached outputs. We do not assume the original $f$ is bijective.

## Known facts

- $N=\ker(f)$ is normal, so $(gN)\cdot(hN)=(g\ast h)N$ defines the quotient operation.
- $f(e_G)=e_K$ and $f(g^{-1})=f(g)^{-1}$.
- The coset test says $gN=hN$ exactly when $g^{-1}\ast h\in N$.
- The image is a subgroup: it contains $f(e_G)$, and products $f(a)\circ f(b)=f(a\ast b)$ and inverses $f(a)^{-1}=f(a^{-1})$ are reached outputs too.

These facts were established in the preceding lessons. We now use them to prove the theorem.

## Construction

Define the proposed map by

$$
\Phi:G/N\longrightarrow\operatorname{im}(f),
\qquad \Phi(gN)=f(g).
$$

One whole coset $gN$ is sent to one output $f(g)$. The formula proposes a map on cosets. First, we must check that choosing a different representative of the same coset does not change its output.

## Well defined

### Assume

Suppose $gN=hN$: two names for the same input coset.

### Use this fact

The coset test gives $g^{-1}\ast h\in N$. By the definition of kernel and the homomorphism properties,

$$
f(g)^{-1}\circ f(h)=f(g^{-1}\ast h)=e_K.
$$

### Conclude

Therefore $f(g)=f(h)$, so $\Phi(gN)=\Phi(hN)$. Choosing a different representative does not change the output. The proposed rule is a well-defined function on cosets.

### Example

For $f(n)=n\bmod3$, $1+3\mathbb Z=4+3\mathbb Z$. Both representatives give remainder $1$. The same input coset gets one definite output.

## Homomorphism

### Take any

Take any two cosets $gN,hN\in G/N$. Compare combining them before mapping with combining their mapped outputs.

### Use this fact

$$
\begin{aligned}
\Phi((gN)\cdot(hN))
&=\Phi((g\ast h)N) &&\text{quotient operation}\\
&=f(g\ast h) &&\text{definition of }\Phi\\
&=f(g)\circ f(h) &&f\text{ is a homomorphism}.
\end{aligned}
$$

### Conclude

$$
\Phi((gN)\cdot(hN))=\Phi(gN)\circ\Phi(hN).
$$

Thus the newly constructed $\Phi$ preserves the operation: it is a homomorphism.

### Example

For remainders modulo $3$, $[2]+[2]=[1]$, then $\Phi$ gives $1$. Mapping first gives $2+2=1\pmod3$. Both routes agree.

## One-to-one

### Assume

Suppose $\Phi(gN)=\Phi(hN)$. By the definition of $\Phi$, this means $f(g)=f(h)$.

### Use this fact

$$
f(g^{-1}\ast h)=f(g)^{-1}\circ f(h)=e_K.
$$

Thus $g^{-1}\ast h\in\ker(f)=N$.

### Conclude

The coset test gives $gN=hN$. Equal outputs of $\Phi$ imply equal input cosets. Therefore $\Phi$ is one-to-one. We are not claiming that $f$ itself is one-to-one.

### Example

For remainders modulo $3$, $\Phi(1+3\mathbb Z)=\Phi(7+3\mathbb Z)=1$. Since $7-1=6$ belongs to the kernel, those input cosets are equal. The original integers $1$ and $7$ are still distinct.

## Onto

### Take any

Take an arbitrary $y\in\operatorname{im}(f)$, the target of $\Phi$.

### Use this fact

By the definition of image, some $g\in G$ satisfies $f(g)=y$. Choose its coset $gN\in G/N$.

### Conclude

$$
\Phi(gN)=f(g)=y.
$$

Every target element is reached. Thus $\Phi$ is onto. Together with the preceding one-to-one check, this proves it is bijective.

### Example

For remainder label $0$, choose $[0]$; for $1$, choose $[1]$; for $2$, choose $[2]$. Every element of the image has a coset partner.

## Conclusion

The first check makes $\Phi$ well defined. The second proves that it is a homomorphism. The third and fourth prove that it is bijective. Therefore $\Phi$ is an isomorphism:

$$
G/\ker(f)\cong\operatorname{im}(f).
$$

The quotient collects inputs with the same output into a single coset; $\Phi$ pairs each coset with its output and preserves the group operation. $\square$
