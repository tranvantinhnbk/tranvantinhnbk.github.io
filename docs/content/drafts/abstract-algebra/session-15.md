---
title: "Part 15: Dihedral groups — rotations and reflections"
slug: "dihedral-groups"
summary: "Build the eight symmetries of a square from a rotation and a reflection, and see geometrically why their order matters."
subject: "Mathematics"
section: "Abstract Algebra / Group Theory"
type: "Learning session"
status: "approved-for-implementation"
---

# Part 15: Dihedral groups — rotations and reflections

Take a square card. Turn it a quarter-turn, or flip it across a mirror line. Its outline can occupy exactly the same place while its labelled corners move. Those motions are group elements we can picture.

**By the end:** identify the eight symmetries of a square, combine a rotation and reflection, prove they form a group, and explain the relation $srs=r^{-1}$ using arrows.

We will use geometry and the permutation composition you already know. Even/odd permutations are not needed here.

## Definition first: symmetry and dihedral group

**Definition — symmetry of a polygon.** A symmetry is a distance-preserving bijection of the plane that maps the polygon onto itself. Labels help us track the motion; they are allowed to change positions.

**Definition — dihedral group.** For $n\ge3$, $D_n$ is the group of all symmetries of a regular $n$-gon, with composition as its operation.

We use the convention that $D_n$ has $2n$ elements. Some books instead put the group size in the subscript, so always check the author's convention. Here $D_4$ means the eight symmetries of a square.

| Piece | What it is |
| --- | --- |
| Object | A square |
| Group element | One whole symmetry motion |
| Operation | Composition: perform one motion, then another |
| Identity | Leave the square where it is |

## Fix the labels before moving anything

Start with this square:

```text
1 ───── 2
│       │
│       │
4 ───── 3
```

The labels run clockwise. When we write $1\mapsto2$, we mean that the corner originally at position $1$ moves to the original position $2$. The numbered reference positions stay fixed throughout our calculations.

Define two particular motions:

- $r$: rotate $90^\circ$ clockwise about the centre.
- $s$: reflect across the vertical line through the centre, exchanging left and right.

| Starting corner position | After $r$ | After $s$ |
| --- | --- | --- |
| $1$ | $2$ | $2$ |
| $2$ | $3$ | $1$ |
| $3$ | $4$ | $4$ |
| $4$ | $1$ | $3$ |

In the cycle notation of Part 14,

$$
r=(1\ 2\ 3\ 4),\qquad s=(1\ 2)(3\ 4).
$$

The two swaps in $s$ happen on separate pairs. Together they describe one reflection.

For a physical picture, the moving labels would look like this:

```text
Original labels     After r             After s

1 ───── 2           4 ───── 1           2 ───── 1
│       │           │       │           │       │
4 ───── 3           3 ───── 2           3 ───── 4
```

These pictures show where labels end up. The arrow table shows each label's destination position. Both describe the same motions from different viewpoints.

## Four rotations

Powers mean repeating the motion. For example, $r^2=rr$ means two quarter-turns, a half-turn.

| Element | Motion |
| --- | --- |
| $e$ | No motion |
| $r$ | $90^\circ$ clockwise |
| $r^2$ | $180^\circ$ |
| $r^3$ | $270^\circ$ clockwise |

Four quarter-turns return every corner to its start:

$$
r^4=e,\qquad r^{-1}=r^3.
$$

Reflecting twice also restores every corner:

$$
s^2=e,\qquad s^{-1}=s.
$$

## Four reflections, eight elements total

Besides $s$, we can reflect and then rotate. As before, the rightmost motion happens first: $rs$ means first $s$, then $r$.

The eight elements are

$$
\boxed{D_4=\{e,r,r^2,r^3,s,rs,r^2s,r^3s\}.}
$$

Here is the complete action on the four corner positions:

| Element | $1\mapsto$ | $2\mapsto$ | $3\mapsto$ | $4\mapsto$ | Kind |
| --- | --- | --- | --- | --- | --- |
| $e$ | $1$ | $2$ | $3$ | $4$ | Rotation by zero |
| $r$ | $2$ | $3$ | $4$ | $1$ | Rotation |
| $r^2$ | $3$ | $4$ | $1$ | $2$ | Rotation |
| $r^3$ | $4$ | $1$ | $2$ | $3$ | Rotation |
| $s$ | $2$ | $1$ | $4$ | $3$ | Reflection in vertical axis |
| $rs$ | $3$ | $2$ | $1$ | $4$ | Reflection in diagonal through $2,4$ |
| $r^2s$ | $4$ | $3$ | $2$ | $1$ | Reflection in horizontal axis |
| $r^3s$ | $1$ | $4$ | $3$ | $2$ | Reflection in diagonal through $1,3$ |

**Why no others?** Corner $1$ has four possible destination corners. Its neighbour $2$ must go to one of the two corners adjacent to that destination, because distances are preserved. Once the images of this edge are chosen, the rest of the square's vertex images are forced. Thus there are at most $4\times2=8$ possibilities. The table exhibits eight distinct symmetries, so it lists them all.

## Why the order matters

Compare $rs$ and $sr$ by tracking one corner, $1$.

| Product | First motion | Second motion | Final result |
| --- | --- | --- | --- |
| $rs$ | $s$: $1\to2$ | $r$: $2\to3$ | $1\to3$ |
| $sr$ | $r$: $1\to2$ | $s$: $2\to1$ | $1\to1$ |

They differ on input $1$, so

$$
rs\ne sr.
$$

Therefore $D_4$ is nonabelian. It still satisfies associativity: changing brackets does not change the sequence of motions. Changing the order can change the result.

## The key relation: a mirror reverses a rotation

The relation is

$$
\boxed{srs=r^{-1}.}
$$

Read the left side as: reflect, rotate clockwise, reflect again. The combined effect is a quarter-turn counterclockwise.

We can prove equality by checking every corner:

| Start | First $s$ | Then $r$ | Last $s$ | Directly under $r^{-1}$ |
| --- | --- | --- | --- | --- |
| $1$ | $2$ | $3$ | $4$ | $4$ |
| $2$ | $1$ | $2$ | $1$ | $1$ |
| $3$ | $4$ | $1$ | $2$ | $2$ |
| $4$ | $3$ | $4$ | $3$ | $3$ |

The final two columns agree everywhere. A square symmetry is determined by its vertex images, so the two motions are equal.

Multiplying $srs=r^{-1}$ on the right by $s$, and using $s^2=e$, gives a useful equivalent form:

$$
sr=r^{-1}s=r^3s.
$$

This explains how to move a reflection past a rotation in a calculation: the rotation reverses direction.

## Proof checklist: why do the symmetries form a group?

**INPUT:** All distance-preserving bijections of the plane taking the square onto itself; operation: composition.

**OUTPUT:** A group, $D_4$.

1. **Closure.** Combining two distance-preserving bijections gives another distance-preserving bijection. Each maps the square onto itself, so their composition does too. It is therefore another symmetry in our collection.
2. **Associativity.** Function composition is associative: $((fg)h)(x)=f(g(h(x)))=(f(gh))(x)$ for every point $x$.
3. **Identity.** The identity motion fixes every point, preserves distances, and maps the square onto itself.
4. **Inverses.** Reverse a symmetry motion. The inverse is again a distance-preserving bijection, and it maps the square onto itself because the original did. Both compositions give the identity.

All four checks hold. Commutativity is not required.

## Connection to permutation groups

Every square symmetry permutes its four vertices. The table represents $D_4$ as a subgroup of $S_4$: compose the vertex permutations exactly as in Parts 13 and 14.

But $D_4$ does not contain every permutation of four vertices. For example, $(1\ 2)$ fixes $3$ and $4$ while swapping $1$ and $2$. That would take the neighbouring pair $1,4$ to the diagonal pair $2,4$, changing its distance. It cannot be a rigid symmetry of the square.

So $S_4$ permits all $24$ rearrangements; the square's geometry permits just $8$ of them.

## Quick reference

| What you need | Fact you can use for this square |
| --- | --- |
| List the elements | $r^k$ and $r^ks$ for $k=0,1,2,3$ |
| Reduce rotation powers | $r^4=e$, so exponents reduce modulo $4$ |
| Undo the clockwise quarter-turn | $r^{-1}=r^3$ |
| Undo the chosen reflection | $s^{-1}=s$ |
| Move $s$ past $r$ | $sr=r^{-1}s$ |
| Disprove commutativity | Show $rs$ and $sr$ differ on one corner |
| Prove two square symmetries equal | Check they have the same images of all four corners |

## Your turn

Use the fixed corner numbering and rightmost-first convention from this lesson.

1. Where does $r^2$ send each corner? Which familiar angle is this?
2. Simplify $r^7$ and $s^2$.
3. Track corner $2$ under $rs$ and $sr$. Does this corner distinguish the two motions too?
4. Use $srs=r^{-1}$ to simplify $srsr$.
5. Does the vertex permutation $(1\ 3)$ represent a symmetry of the square? If yes, identify its mirror line.
6. Explain why closure requires that combining two allowed motions gives another allowed motion, rather than a new ninth element outside $D_4$.

The next planned lesson builds groups another way: direct products, where an element is a pair and the operation works component by component.
