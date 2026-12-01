---
title: "Part 11: Isomorphisms — same structure, different labels"
slug: "isomorphisms"
summary: "Pair two groups element by element and check whether their operations follow the same pattern."
subject: "Mathematics"
section: "Abstract Algebra / Group Theory"
type: "Learning session"
status: "approved-for-implementation"
---

# Part 11: Isomorphisms — same structure, different labels

Two groups can use different objects and still follow the same rules for combining them. An isomorphism gives each element a new label without changing that pattern.

**By the end:** explain the two requirements for an isomorphism, distinguish it from a general homomorphism, and pair the quotient $\mathbb Z/3\mathbb Z$ with remainder addition.

## The general definition

**Definition — Key distinction.** Both homomorphisms and isomorphisms preserve the operation. A general homomorphism does **not** have to be bijective: it may merge different inputs or miss target elements. An isomorphism is a homomorphism that **is bijective**. In short: **isomorphism = bijective homomorphism**.

Let $(G,\ast)$ and $(K,\circ)$ be groups. Their operation symbols can describe different operations. $G$ is the **domain** (input group), and $K$ is the **codomain** (declared target group).

**Definition — bijective.** A function is bijective when it is both injective and surjective:

- **Injective (one-to-one):** $\phi(a)=\phi(b)$ implies $a=b$. Different inputs cannot merge.
- **Surjective (onto):** for every $y\in K$, there is an $x\in G$ with $\phi(x)=y$. Every target element is reached.

**Definition — isomorphism.** A function $\phi:G\to K$ is a group isomorphism if it is bijective and, for every $a,b\in G$,

$$
\phi(a\ast b)=\phi(a)\circ\phi(b).
$$

If such a map exists, we write $G\cong K$ and say that the groups are **isomorphic**.

The two checks are separate: pair every element exactly once, and preserve how elements combine. Equal sizes alone do not establish an isomorphism. A bijection that scrambles the operation is not enough either.

## Start with three familiar pairs

Compare these two groups:

| Quotient group: cosets under coset addition | Remainder group: labels under addition modulo $3$ |
| --- | --- |
| $[0]=3\mathbb Z$ | $0$ |
| $[1]=1+3\mathbb Z$ | $1$ |
| $[2]=2+3\mathbb Z$ | $2$ |

The left-hand objects are whole sets of integers. The right-hand objects are individual remainder labels. Pair them by $\phi([r])=r$, using the unique remainder $r\in\{0,1,2\}$.

Each coset gets exactly one label. No two different cosets get the same label, and every target label is used. We call a pairing with these properties **bijective**: it is both one-to-one and onto.

## The operation must match too

Follow one calculation through the pairing:

$$
[2]+[2]=[1]
\qquad\longleftrightarrow\qquad
2+2=1\pmod3.
$$

On the left, combine cosets and then label the result. On the right, label each coset first and then combine the labels. Both routes give $1$.

This works for every pair. If $r,s\in\{0,1,2\}$, then

$$
\phi([r]+[s])=(r+s)\bmod3
=\phi([r])+\phi([s])\pmod3.
$$

The pairing preserves the operation, just like the homomorphisms in Part 8. Because it is also bijective, it is an **isomorphism**.

## Why the original remainder map is different

The original map $q:\mathbb Z\to\{0,1,2\}$, $q(n)=n\bmod3$, is a homomorphism. It is not an isomorphism: for example, $q(1)=q(4)=1$, even though $1\ne4$. It merges different inputs.

Passing to the quotient first puts those inputs into the same coset. Then $\phi:\mathbb Z/3\mathbb Z\to\{0,1,2\}$ pairs the three cosets with the three outputs, without merging distinct cosets.

| Map | Preserves addition? | Bijective? | Isomorphism? |
| --- | --- | --- | --- |
| $q:n\mapsto n\bmod3$ from integers | Yes | No | No |
| $\phi:[r]\mapsto r$ from the quotient | Yes | Yes | Yes |

This is why the quotient is useful: it collects the inputs that the remainder map treats alike, allowing a bijective correspondence with its outputs. The first isomorphism theorem will generalize this example in the next lesson.

## A second example: integers and even integers

Define $d:(\mathbb Z,+)\to(2\mathbb Z,+)$ by $d(n)=2n$.

Every even integer is reached: $2k$ comes from $k$. No two inputs merge: if $2a=2b$, then $a=b$. Finally,

$$
d(a+b)=2(a+b)=2a+2b=d(a)+d(b).
$$

Therefore $(\mathbb Z,+)\cong(2\mathbb Z,+)$. The pairing is $\ldots,-2\leftrightarrow-4,-1\leftrightarrow-2,0\leftrightarrow0,1\leftrightarrow2,2\leftrightarrow4,\ldots$.

The codomain matters. If we instead define $d:\mathbb Z\to\mathbb Z$ by the same formula, odd target integers are never reached. That map is a homomorphism but not an isomorphism onto $\mathbb Z$.

## One small check before moving on

For the doubling map $d:(\mathbb Z,+)\to(2\mathbb Z,+)$:

1. Which target element pairs with $-3$? Which input pairs with $10$?
2. Compare $d(2+3)$ with $d(2)+d(3)$.
3. Why is the codomain $2\mathbb Z$ important when calling this an isomorphism?

The dedicated Parts 1–10 exercise set remains a separate checkpoint. You can return to it later; these three questions only check this new idea.
