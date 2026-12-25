In the twin paradox, one twin stays at home while the other travels to a distant star and back, and is found to be the younger of the two. This is a summary of my third year project at the University of Nottingham (autumn 2018), supervised by Dr Jorma Louko, which asks what happens when space is closed. The traveller can then come home without turning around, and the usual explanation no longer applies.

### Background

Special relativity states that a moving clock runs slow. Each twin sees the other move, and so each expects the other to be younger. In ordinary space there is no contradiction, since the traveller has to turn around. The one who turns has changed from one inertial frame (the point of view of an observer who moves at a constant velocity) to another, and it is this which makes the two journeys different.

Now suppose that space is periodic, such that anyone who travels a distance $L$ in a straight line arrives where they began. This is the surface of a cylinder, with space around it and time along it. A cylinder can be made from a flat sheet of paper without stretching it, and thus special relativity still holds at every point. Jill stays at home, Jack sets off at a speed $v$, and he passes her again without ever having fired his engines. Which of them is older?

The project is a review. It brings together the work of Peters (1983), Low (1990), Dray (1990), Barrow and Levin (2001) and Uzan et al. (2002), with the calculations worked through in the same notation.

### The answer

With the speed of light set to 1, one trip takes

$$t = \frac{L}{v} \ \text{ for Jill,} \qquad \tilde t = \frac{L}{\gamma v} \ \text{ for Jack,}$$

where $\gamma = 1/\sqrt{1-v^2}$.

At $v = 0.6$ and with $L = 1$, for example, 1.67 passes for Jill and 1.33 for Jack. Jack is the younger, and he agrees.

The reason is that the two are not in the same position, even though neither accelerates. In a closed space there are copies of each twin, one for each trip around. In Jill's frame every copy of Jack leaves at the same moment. In Jack's own frame they leave one after another, a time $\gamma v L$ apart, as shown in Figure 9. If he sets his clocks one by one around the universe, he finds upon returning to the first that it disagrees with the last. Only in Jill's frame can clocks be set to agree everywhere.

[![Two space-time diagrams. In Jill's frame the copies of Jack depart at the same time. In Jack's frame they depart at three different times](/photos/projects/twins-frames.webp)](/photos/projects/twins-frames.webp)
<center><b>Figure 9:</b> The departures in each frame for v = 0.6, redrawn from the equations of the project (its Figure 14).</center>

There is, therefore, a preferred frame. This does not contradict relativity, which holds locally. An experiment in a closed room still cannot tell Jack from Jill. It is the shape of space as a whole which singles out one of them.

### Measuring the universe with a torch

Jack can find out that he is the one who moves. He shines a light in both directions, and waits for each to come back around. The light sent against his motion meets him first, after a time $\tau_A$ on his own clock, and the other after $\tau_B$:

$$\tau_A = \frac{L\sqrt{1-v^2}}{1+v}, \qquad \tau_B = \frac{L\sqrt{1-v^2}}{1-v}.$$

These can be rearranged to give both the size of the universe and his speed,

$$L = \sqrt{\tau_A\,\tau_B}, \qquad v = \frac{\tau_B-\tau_A}{\tau_B+\tau_A}.$$

For example, suppose that the universe is 1 light-year around. If the first flash returns after 0.5 years and the second after 2, then $L = \sqrt{0.5 \times 2} = 1$ and $v = 1.5/2.5 = 0.6$, as shown in Figure 10. For anyone at rest with respect to Jill, both flashes return at the same moment.

[![A space-time diagram. The light sent left meets Jack at A, when his clock reads 0.50. The light sent right catches him at B, when it reads 2.00](/photos/projects/twins-torch.webp)](/photos/projects/twins-torch.webp)
<center><b>Figure 10:</b> The two flashes in Jill's frame for v = 0.6, redrawn from the equations of the project (its Figure 16). The dotted lines are copies of home.</center>

This is a speed with respect to the shape of space, and is only learned once the light has been all the way around.

### When both twins move

If Jill moves as well, the three quantities that the twins can measure are the speed $v$ between them, and the times $\tau_\text{Jack}$ and $\tau_\text{Jill}$ that each records between two meetings. These are sufficient to find the speed of each with respect to the universe,

$$v_\text{Jill} = \frac{\tau_\text{Jack} - \tau_\text{Jill}\sqrt{1-v^2}}{v\,\tau_\text{Jack}}, \qquad v_\text{Jack} = \frac{\tau_\text{Jill} - \tau_\text{Jack}\sqrt{1-v^2}}{v\,\tau_\text{Jill}},$$

and from either of these the size of the universe follows (the signs here correct those printed on page 44 of the project).

### More dimensions

The same argument was repeated on a torus, which is closed in two directions. Each journey can be described by how many times it winds around each of them. A journey that turns back can be shrunk to a point, as with a loop of string on a table, whereas one that goes around the torus cannot. The twin whose path does not wind around space, and who does not accelerate, is the oldest. The calculation was also made for three closed dimensions, with the same result.

### Limitations

- Our own universe expands, which this treatment does not include beyond a short discussion.
- There is no evidence that space is closed in this way. If it is, the distance around is larger than we can observe.

The [full project](/pdf/special-rel.pdf) contains the derivations, the diagrams and the code.
