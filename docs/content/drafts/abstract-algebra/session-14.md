---
title: "Part 14: Cycles and transpositions — writing permutations clearly"
slug: "cycles-transpositions-and-alternating-groups"
summary: "Read permutations as cycles, build them from swaps, and use even and odd swap counts to identify the alternating group."
subject: "Mathematics"
section: "Abstract Algebra / Group Theory"
type: "Learning session"
status: "approved-for-implementation"
---

# Part 14: Cycles and transpositions — writing permutations clearly

In Part 13, we named six whole functions $e,s,t,u,r,q$. But those letters only tell us what a permutation does if we remember the table. Cycle notation puts the arrows directly into its name.

**By the end:** read and compose cycles, reverse them to find inverses, express cycles as swaps, and explain what even and odd mean for a permutation.

Read this lesson in two passes if needed: start with cycles and swaps, then return to the even/odd proof and alternating group.

## Definition first: a cycle

**Definition — cycle.** For distinct elements $a_1,\ldots,a_k$, with $k\ge2$, the cycle

$$
(a_1\ a_2\ \cdots\ a_k)
$$

is the permutation sending $a_1$ to $a_2$, $a_2$ to $a_3$, and so on, with $a_k$ returning to $a_1$. It fixes every element of the underlying set not listed in the cycle.

For example, in $S_3$,

$$
(1\ 2\ 3):\qquad 1\mapsto2,\quad2\mapsto3,\quad3\mapsto1.
$$

These parentheses describe arrows, not a set or a multiplication of the numbers. The last entry always points back to the first.

| Part 13 name | Cycle notation | Meaning |
| --- | --- | --- |
| $e$ | $e$ | Fix everything |
| $s$ | $(1\ 2)$ | Swap $1$ and $2$, fix $3$ |
| $t$ | $(2\ 3)$ | Swap $2$ and $3$, fix $1$ |
| $u$ | $(1\ 3)$ | Swap $1$ and $3$, fix $2$ |
| $r$ | $(1\ 2\ 3)$ | $1\to2\to3\to1$ |
| $q$ | $(1\ 3\ 2)$ | $1\to3\to2\to1$ |

So $(1\ 2\ 3)$ is one element of $S_3$, not the whole group.

## Same arrows, different starting point

$$
(1\ 2\ 3)=(2\ 3\ 1)=(3\ 1\ 2).
$$

All three names give exactly the same arrows. We have only changed where we start reading the loop.

But $(1\ 3\ 2)$ reverses those arrows and is a different permutation. For example, it sends $1$ to $3$ rather than $2$.

To prove two permutations equal, compare their outputs on every element. To prove them different, find one input with different outputs.

## Composition still means rightmost first

We write adjacent cycles for composition:

$$
(1\ 2)(2\ 3)=(1\ 2)\circ(2\ 3).
$$

Apply $(2\ 3)$ first, then $(1\ 2)$.

| Start | After $(2\ 3)$ | After $(1\ 2)$ |
| --- | --- | --- |
| $1$ | $1$ | $2$ |
| $2$ | $3$ | $3$ |
| $3$ | $2$ | $1$ |

The result sends $1\to2\to3\to1$, hence

$$
(1\ 2)(2\ 3)=(1\ 2\ 3).
$$

This is exactly $s\circ t=r$ from Part 13, now written using informative names. Reversing the order gives

$$
(2\ 3)(1\ 2)=(1\ 3\ 2).
$$

Cycles sharing elements need not commute.

## Separate loops: disjoint cycles

**Definition — disjoint cycles.** Cycles are disjoint when their lists contain no common element.

In $S_5$, consider the permutation with this table:

| Input | $1$ | $2$ | $3$ | $4$ | $5$ |
| --- | --- | --- | --- | --- | --- |
| Output | $3$ | $1$ | $2$ | $5$ | $4$ |

Follow $1$: $1\to3\to2\to1$. That gives $(1\ 3\ 2)$.

Choose an unused element, $4$: $4\to5\to4$. That gives $(4\ 5)$.

Therefore the whole permutation is

$$
\sigma=(1\ 3\ 2)(4\ 5).
$$

The loops are disjoint. Each acts only on its own elements, so applying them in either order gives the same result. Elements outside both loops stay fixed.

**Useful fact:** every permutation of a finite set can be written as disjoint cycles, with fixed points usually omitted. To see why, start at an element and follow its arrows. Finiteness forces a repetition; injectivity prevents the path from first entering a loop somewhere other than its starting point. Thus it returns to its start. Repeat with an unused element until all elements are accounted for. The decomposition is unique apart from the order of the disjoint cycles, the starting point used in each loop, and whether fixed points are written.

## Inverses: reverse the arrows

For $r=(1\ 2\ 3)$, reverse every arrow:

$$
r^{-1}=(1\ 3\ 2).
$$

Following $r$ and then $r^{-1}$ restores every element, and so does the reverse order. That verifies both inverse equations.

In general,

$$
(a_1\ a_2\ \cdots\ a_k)^{-1}
=(a_1\ a_k\ a_{k-1}\ \cdots\ a_2).
$$

For a product, remember the rule from earlier lessons:

$$
(\alpha\beta)^{-1}=\beta^{-1}\alpha^{-1}.
$$

## Definition: a transposition

**Definition — transposition.** A transposition is a permutation that swaps exactly two elements and fixes all others. In cycle notation, it is a cycle of length two: $(a\ b)$, where $a\ne b$.

Examples in $S_3$ are $(1\ 2)$, $(2\ 3)$ and $(1\ 3)$.

Every transposition is its own inverse:

$$
(a\ b)(a\ b)=e.
$$

It is still one group element, even though two numbers appear in its name.

## Build a cycle from swaps

We already computed

$$
(1\ 2\ 3)=(1\ 2)(2\ 3).
$$

Another expression for the same permutation is

$$
(1\ 2\ 3)=(1\ 3)(1\ 2).
$$

The swap factors can differ while the final arrows agree.

**General fact:** a cycle of length $k$ can be expressed using $k-1$ transpositions:

$$
(a_1\ a_2\ \cdots\ a_k)
=(a_1\ a_k)(a_1\ a_{k-1})\cdots(a_1\ a_2).
$$

**Why?** Read rightmost first. The input $a_1$ moves immediately to $a_2$ and then stays there. For $2\le i<k$, the input $a_i$ first reaches $a_1$ in the swap $(a_1\ a_i)$, then reaches $a_{i+1}$ in the next swap; later swaps leave it there. Finally $a_k$ reaches $a_1$ in the last swap. All unlisted elements stay fixed. These are exactly the cycle's arrows.

Since every permutation decomposes into cycles, every permutation is a product of transpositions. The identity can use zero transpositions, or two identical ones.

## Even and odd: can the choice of swaps change the answer?

**Definition — even or odd permutation.** A permutation is even if it can be written as a product of an even number of transpositions, and odd if it can be written as a product of an odd number.

We must prove that a permutation cannot be both. Different expressions may have different lengths: inserting $(1\ 2)(1\ 2)=e$ adds two swaps without changing the permutation. The claim is that their lengths always have the same even/odd status.

### A way to check that does not depend on a chosen expression

Write the outputs in input order: $\sigma(1),\ldots,\sigma(n)$.

**Definition — inversion.** An inversion is a pair of positions $i<j$ with $\sigma(i)>\sigma(j)$. Let $I(\sigma)$ be the number of these pairs.

For $(1\ 2\ 3)$, the output list is $2,3,1$. The pairs $2>1$ and $3>1$ are inversions, so $I=2$.

### Why every swap changes inversion parity

First swap two adjacent entries in an output list. Their own order reverses, changing their inversion contribution by one. Every other entry is either before both or after both; its total inversion contribution with the pair stays the same. Thus the inversion count changes by $1$ or $-1$, switching between even and odd.

Now exchange positions $i<j$ that are not necessarily adjacent. Move the entry at $i$ to $j$ using $j-i$ adjacent swaps. Then move the original entry from $j$, now at $j-1$, back to $i$ using $j-i-1$ adjacent swaps. The entries between them return to their original positions. The total is

$$
2(j-i)-1,
$$

an odd number. Therefore exchanging any two positions switches inversion parity too.

Starting from the identity's list $1,\ldots,n$, which has zero inversions, right-composing by a transposition swaps two positions in that list. Each such factor switches inversion parity. After $m$ factors,

$$
m\equiv I(\sigma)\pmod2.
$$

The right-hand side depends only on the resulting permutation. Therefore every transposition expression for that permutation has the same parity. Even/odd is well-defined.

## The alternating group: a familiar subgroup in S3

**Definition — alternating group.** $A_n$ is the set of all even permutations in $S_n$, with composition.

In $S_3$, the identity uses zero swaps, and each of the two length-three cycles uses two. Each transposition is odd. Hence

$$
A_3=\{e,(1\ 2\ 3),(1\ 3\ 2)\}.
$$

To prove it is a subgroup, use the shortcut from our cheatsheet:

1. It is nonempty: $e$ is even.
2. For even $\alpha,\beta$, reversing an even-length transposition expression for $\beta$ gives an even-length expression for $\beta^{-1}$, because each swap is its own inverse. Concatenating the expressions for $\alpha$ and $\beta^{-1}$ still uses an even number of swaps. Thus $\alpha\beta^{-1}\in A_n$.

Therefore $A_n\le S_n$.

There is also a connection to kernels. Define the sign map

$$
\operatorname{sgn}:S_n\longrightarrow\{+1,-1\}
$$

by assigning $+1$ to even permutations and $-1$ to odd ones. The target uses multiplication. Concatenating swap expressions adds their lengths, so

$$
\operatorname{sgn}(\alpha\beta)
=\operatorname{sgn}(\alpha)\operatorname{sgn}(\beta).
$$

Thus sign is a homomorphism. Its kernel is precisely $A_n$, so our earlier kernel theorem gives the stronger result

$$
\boxed{A_n\trianglelefteq S_n.}
$$

Here the target identity is $+1$, so the even permutations are the kernel.

## Quick reference

| Task | What to do |
| --- | --- |
| Read a cycle | Follow each entry to the next; wrap the last to the first |
| Handle an omitted element | Leave it fixed |
| Compose cycles | Apply the rightmost factor first, following each input |
| Find the inverse of a cycle | Reverse its arrows |
| Decompose a permutation | Follow one loop, then start again at an unused element |
| Find the parity of a length-$k$ cycle | Use $k-1$ swaps: even when $k$ is odd, odd when $k$ is even |
| Check membership in $A_n$ | Check that the permutation is even |

## Your turn

1. In $S_4$, list every arrow of $(1\ 3\ 2)$. Where does $4$ go?
2. Are $(1\ 2\ 3)$ and $(2\ 3\ 1)$ equal? Justify using their arrows.
3. Compute $(1\ 2)(2\ 3)$ and $(2\ 3)(1\ 2)$, rightmost first.
4. Find the inverse of $(1\ 2\ 3\ 4)$ and check both compositions return the identity.
5. Express $(1\ 2\ 3\ 4)$ as three transpositions. Is it even or odd?
6. In $S_4$, decide whether $(1\ 2)(3\ 4)$ belongs to $A_4$. Explain using its swap count.

The next planned lesson returns to geometry: rotations and reflections of a polygon, and the dihedral groups they form.
