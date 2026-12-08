---
title: "Part 13: Permutation groups — combining rearrangements"
slug: "permutation-groups"
summary: "Build a group from reversible rearrangements of three objects and see why combining moves can depend on their order."
subject: "Mathematics"
section: "Abstract Algebra / Group Theory"
type: "Learning session"
status: "approved-for-implementation"
---

# Part 13: Permutation groups — combining rearrangements

What can a group element actually look like? It can be a reversible rearrangement. Combining two rearrangements means performing one after the other.

**By the end:** define a permutation, compose two permutations, identify the identity and inverses, and explain why a group need not be commutative.

## Definition first: what is a permutation?

**Definition — permutation.** A permutation of a set $X$ is a bijection from $X$ to itself:

$$
\sigma:X\longrightarrow X.
$$

Every input has exactly one output, different inputs have different outputs, and every element of $X$ is reached. The Greek letter $\sigma$ (sigma) is simply a name for this function.

For a finite set, think of assigning each object a new position: every object gets one position, with no collisions or empty positions.

For $X=\{1,2,3\}$, this is a permutation:

| Input | Output under $s$ |
| --- | --- |
| $1$ | $2$ |
| $2$ | $1$ |
| $3$ | $3$ |

It swaps $1$ and $2$ while fixing $3$. Fixing an element is allowed.

A rule sending both $1$ and $2$ to $2$ is not a permutation: it merges inputs and cannot be reversed uniquely.

## What are the group elements and the operation?

**Definition — symmetric group.** For a positive integer $n$, $S_n$ is the set of all permutations of $\{1,\ldots,n\}$, equipped with function composition.

**Definition — composition.** For permutations $\sigma$ and $\tau$,

$$
(\sigma\circ\tau)(x)=\sigma(\tau(x)).
$$

Apply $\tau$ first, then $\sigma$. We use the standard rightmost-first convention throughout this lesson.

| Piece | In this example |
| --- | --- |
| Objects being rearranged | $1,2,3$ |
| One group element | A whole permutation, such as $s$ |
| The group | $S_3$: all permutations of those three objects |
| Group operation | Composition: do one permutation, then the other |

The numbers $1,2,3$ are not the elements of $S_3$. The reversible functions acting on them are.

## See all six elements of S3

Each row below specifies one whole function. The letters are just names; $e$ denotes the identity.

| Permutation | Output of $1$ | Output of $2$ | Output of $3$ | Description |
| --- | --- | --- | --- | --- |
| $e$ | $1$ | $2$ | $3$ | Fix everything |
| $s$ | $2$ | $1$ | $3$ | Swap $1$ and $2$ |
| $t$ | $1$ | $3$ | $2$ | Swap $2$ and $3$ |
| $u$ | $3$ | $2$ | $1$ | Swap $1$ and $3$ |
| $r$ | $2$ | $3$ | $1$ | Send $1\to2\to3\to1$ |
| $q$ | $3$ | $1$ | $2$ | Send $1\to3\to2\to1$ |

Why exactly six? Choose the output of $1$ in three ways, the output of $2$ in two remaining ways, and the output of $3$ in one remaining way:

$$
|S_3|=3\times2\times1=6.
$$

The same counting gives $|S_n|=n!$, where $n!=n(n-1)\cdots1$.

## Combine two swaps, one input at a time

Compute $s\circ t$. First apply $t$, then $s$:

| Start | After $t$ | After $s$ | Final mapping |
| --- | --- | --- | --- |
| $1$ | $1$ | $2$ | $1\mapsto2$ |
| $2$ | $3$ | $3$ | $2\mapsto3$ |
| $3$ | $2$ | $1$ | $3\mapsto1$ |

Compare the final column with the six-element table: it is $r$. Therefore $s\circ t=r$.

We have combined two group elements and obtained another group element. To identify the whole resulting permutation, follow every input.

## Reverse the order

Now compute $t\circ s$. Apply $s$ first, then $t$:

| Start | After $s$ | After $t$ | Final mapping |
| --- | --- | --- | --- |
| $1$ | $2$ | $3$ | $1\mapsto3$ |
| $2$ | $1$ | $1$ | $2\mapsto1$ |
| $3$ | $3$ | $2$ | $3\mapsto2$ |

This is $q$, so

$$
s\circ t=r\ne q=t\circ s.
$$

**Definition — abelian group.** A group is abelian when $ab=ba$ for every pair of its elements. A group that does not satisfy this is nonabelian.

The pair $s,t$ proves that $S_3$ is nonabelian. It is enough to find one pair whose order matters.

This does not break associativity. Associativity changes the brackets; commutativity changes the order of the factors.

## Proof checklist: why is Sn a group?

**INPUT:** All bijections of $X=\{1,\ldots,n\}$, with composition.

**OUTPUT:** $(S_n,\circ)$ is a group.

We must establish all four conditions below. These are proof obligations; commutativity is not one of them.

### 1. Closure

Take permutations $\sigma,\tau$ of $X$. Their composition still maps $X$ to $X$.

It is injective: if $\sigma(\tau(x))=\sigma(\tau(y))$, injectivity of $\sigma$ gives $\tau(x)=\tau(y)$, and injectivity of $\tau$ gives $x=y$.

It is surjective: for any $z\in X$, first find $y$ with $\sigma(y)=z$, then find $x$ with $\tau(x)=y$. Thus $(\sigma\circ\tau)(x)=z$.

So $\sigma\circ\tau$ is a bijection, hence belongs to $S_n$.

### 2. Associativity

For any three permutations, both bracketings apply $\rho$, then $\tau$, then $\sigma$. For every $x\in X$,

$$
((\sigma\circ\tau)\circ\rho)(x)
=\sigma(\tau(\rho(x)))
=(\sigma\circ(\tau\circ\rho))(x).
$$

The functions agree on every input, so they are equal.

### 3. Identity

The identity permutation is $e(x)=x$. It is a bijection and satisfies

$$
e\circ\sigma=\sigma=\sigma\circ e.
$$

For $S_3$, this is the first row of the six-element table.

### 4. Inverses

Every permutation $\sigma$ is a bijection, so each output has a unique input. Reverse every arrow to define $\sigma^{-1}$. This reverse map is also a bijection of $X$ and satisfies

$$
\sigma^{-1}\circ\sigma=e=\sigma\circ\sigma^{-1}.
$$

For example, $s^{-1}=s$: doing the same swap twice restores every input. Also $r^{-1}=q$: reverse the arrows of $r$ and you obtain $q$.

All four checks hold. Therefore $S_n$ is a group under composition.

## Facts you can now use

| Fact | Assumption or reason |
| --- | --- |
| A permutation is reversible | It is a bijection from a set to itself |
| $\sigma\circ\tau$ is a permutation | Both factors are permutations of the same set |
| $e(x)=x$ is the identity | It fixes every input |
| A swap is its own inverse | Swapping the same two elements twice restores them |
| $(\sigma\circ\tau)^{-1}=\tau^{-1}\circ\sigma^{-1}$ | Undo the last move first, as for any group product |
| $S_3$ is nonabelian | The explicit pair $s,t$ does not commute |

For a finite set, a quick permutation test is: list every output and check that every element of the set appears exactly once. To prove two permutations equal, check that they agree on every input. To prove them unequal, one differing input is enough.

## Your turn

Use the six-element table and the rightmost-first convention.

1. A rule sends $1\mapsto2$, $2\mapsto2$, $3\mapsto1$. Is it a permutation? State which condition fails.
2. Calculate $s\circ s$ by following $1,2,3$. Which group element do you obtain?
3. Calculate $t\circ r$. Which row of the table matches the result?
4. Reverse the arrows of $r$. Explain why the result is its inverse.
5. Someone says that $s\circ t\ne t\circ s$ violates the group definition. Which two properties have they confused?

## Why this is useful next

We now have a concrete group where order matters. Later lessons can use it to test subgroup and normality claims, rather than relying only on integer addition, where every subgroup is normal. Part 14 will introduce cycle notation so we can write permutations without listing every arrow.
