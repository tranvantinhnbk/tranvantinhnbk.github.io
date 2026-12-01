---
title: "Part 10: Normal subgroups and kernels — when a quotient works"
slug: "normal-subgroups-and-kernels"
summary: "Understand normality, prove that a homomorphism's kernel is normal, and connect equal outputs to cosets."
subject: "Mathematics"
section: "Abstract Algebra"
type: "Learning session"
status: "approved-for-implementation"
---

# Part 10: Normal subgroups and kernels — when a quotient works

Part 9 treated whole cosets as elements of a quotient group. We needed its operation to give the same result coset regardless of representatives. Normal subgroups guarantee this. Part 8 already gave us an important source of normal subgroups: kernels of homomorphisms.

**By the end:** recognize normality, explain why every kernel is a normal subgroup, and show that two inputs have the same image exactly when they lie in the same kernel coset.

## Definitions and notation first

Let $G$ and $K$ be groups. Their identities are $e_G$ and $e_K$; these are the elements that do nothing under their respective operations.

**Definition — normal subgroup.** A subgroup $N\le G$ is normal if $gN=Ng$ for every $g\in G$. The symbol $\le$ means subgroup; $N\trianglelefteq G$ means normal subgroup. Here $gN$ and $Ng$ are sets, not individual products.

**Definition — kernel.** For a group homomorphism $f:G\to K$,

$$
\ker(f)=\{x\in G:f(x)=e_K\}.
$$

The kernel is the set of inputs mapped to the target identity. It is always a normal subgroup of the source group $G$. The visual example comes next; the general proof is available under Go deeper.

## Return to a familiar map

Let $f:(\mathbb Z,+)\to(\{0,1\},+\bmod 2)$ be $f(n)=n\bmod 2$.

| Inputs | Common output | Set of those inputs |
| --- | --- | --- |
| All even integers | $0$ | $2\mathbb Z$ |
| All odd integers | $1$ | $1+2\mathbb Z$ |

The inputs sent to the target identity form the kernel: $\ker(f)=2\mathbb Z$. In particular, $f(1)=f(5)$ because $5-1=4$ is in the kernel. The map cannot distinguish these inputs by their output. The quotient $\mathbb Z/2\mathbb Z$ groups them into the same coset.

## First, one easy comparison

```interactive:kernel-comparison
```

Use the remainder map $q(n)=n\bmod 3$. Compare $4$ and $10$: both give output $1$. Their difference is $10-4=6$, a multiple of $3$, so both belong to $1+3\mathbb Z$.

Now compare $4$ and $8$: the outputs are $1$ and $2$. Their difference is $4$, which is not a multiple of $3$, so their cosets are different.

The kernel is the bucket that maps to $0$: $\ker(q)=3\mathbb Z$. The useful idea is: **same output exactly when the difference belongs to the kernel**. For these additive integer examples, that also means the same coset.

Normality explains why a subgroup can support quotient operations. In our integer examples, every subgroup is normal because addition commutes. The remaining sections develop the general definition and proof; read them after this example feels comfortable.

## What does normal mean?

**Definition — normal subgroup.** A subgroup $N\le G$ is normal if $gN=Ng$ for every $g\in G$. We write $N\trianglelefteq G$.

Here $gN=\{gn:n\in N\}$ and $Ng=\{ng:n\in N\}$. Equality means these two sets contain the same elements. It does not require $gn=ng$ for each particular $n$.

An equivalent test is that $gng^{-1}\in N$ for every $g\in G$ and $n\in N$. To see the connection, suppose $gN=Ng$. Then $gn=n'g$ for some $n'\in N$, so $gng^{-1}=n'\in N$. Conversely, if every such conjugate lies in $N$, then $gn=(gng^{-1})g\in Ng$, giving $gN\subseteq Ng$. Applying the same condition to $g^{-1}$ gives the reverse inclusion.

Every subgroup of an abelian group is normal: commuting elements gives $gN=Ng$. In particular, $2\mathbb Z$ and $3\mathbb Z$ are normal in $(\mathbb Z,+)$. Thus the quotient operations in Part 9 work.

## Define a kernel in any group

Let $f:G\to K$ be a group homomorphism. We use multiplication notation in both groups, and write $e_G$ and $e_K$ for their respective identities.

**Definition — kernel.**

$$
\ker(f)=\{x\in G\mid f(x)=e_K\}.
$$

The kernel is a set of inputs in $G$. It consists of all inputs that map to the single identity element in $K$.

First note two useful consequences of preserving the operation. Since $f(e_G)=f(e_G)f(e_G)$, cancellation in $K$ gives $f(e_G)=e_K$. Also, $f(x)f(x^{-1})=f(e_G)=e_K$, so $f(x^{-1})=f(x)^{-1}$.

## Why every kernel is a subgroup

Write $N=\ker(f)$. The identity $e_G$ belongs to $N$. If $x,y\in N$, then

$$
f(xy)=f(x)f(y)=e_Ke_K=e_K,
$$

so $xy\in N$. Likewise, $f(x^{-1})=f(x)^{-1}=e_K$, so $x^{-1}\in N$. Associativity is inherited from $G$. Therefore $N\le G$.

## Why every kernel is normal

Take any $g\in G$ and $n\in N$. Then

$$
f(gng^{-1})=f(g)f(n)f(g)^{-1}
=f(g)e_Kf(g)^{-1}=e_K.
$$

Thus $gng^{-1}\in N$. The normality test gives $\ker(f)\trianglelefteq G$. Consequently $G/\ker(f)$ is a quotient group with a well-defined operation on its cosets.

## Same output means same kernel coset

For any $a,b\in G$,

$$
f(a)=f(b)
\quad\Longleftrightarrow\quad
f(a^{-1}b)=e_K
\quad\Longleftrightarrow\quad
a^{-1}b\in N
\quad\Longleftrightarrow\quad
aN=bN.
$$

The first equivalence uses $f(a^{-1}b)=f(a)^{-1}f(b)$. The last is the coset equality test from Part 6. So each output reached by the map corresponds to exactly one coset of its kernel.

For parity, $f(1)=f(5)=1$ and $1+2\mathbb Z=5+2\mathbb Z$. For the remainder map $q(n)=n\bmod 3$, the kernel is $3\mathbb Z$. We have $q(-1)=q(2)=2$ and $-1+3\mathbb Z=2+3\mathbb Z$.

This is the connection we wanted: a homomorphism groups inputs by common outputs, and those groups of inputs are exactly the cosets of its kernel. The first isomorphism theorem, in a later session, will make the relationship between the resulting quotient and the image precise.

## Try it

1. For $q:(\mathbb Z,+)\to(\{0,1,2\},+\bmod 3)$, $q(n)=n\bmod 3$, list several kernel elements. Why is the kernel normal?
2. Do $4$ and $10$ lie in the same kernel coset for this map? Check their outputs and their difference.
3. Do $4$ and $8$ lie in the same kernel coset? Explain.
4. If $f:G\to K$ is a homomorphism and $n\in\ker(f)$, why must $gng^{-1}$ also belong to the kernel for every $g\in G$?

**Hint.** For question 4, apply $f$ to the entire expression and use $f(n)=e_K$.
