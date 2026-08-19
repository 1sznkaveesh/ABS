# PROFESSOR_60SEC_PITCH.md

*Read this aloud, naturally. It should sound like you are telling your professor what your project is about, not reading a paper.*

---

"So — my project started with a robot safety problem. There's a really fast quadrupedal robot that needs to run toward far goals while dodging obstacles. The system that does this — it's a published method from last year — has a clever trick: a small neural network that constantly scores 'how risky is it right now?' and, when the score crosses a threshold, hands control to a slow, conservative fallback policy. The fast policy runs; the safety network babysits.

The published system works — but its own authors say it fails when the robot meets situations it wasn't trained on. So I asked the obvious practical question: if you retrain that safety network online, from the robot's own ordinary experience, can you fix that failure?

And the answer is... yes and no. Retraining it fixes the far-goal problem almost completely — collisions there drop by about a hundredfold. But here's the catch: the same retraining quietly breaks everyday safety. Ordinary situations that used to trigger the fallback stop triggering it, and collisions-without-protection go up several-fold. You fix far goals, you break normal life.

So I dug into why. The training signal for this network is mostly its own predictions — only about two tenths of a percent of the data is a real, grounded 'this is dangerous' label. That tiny signal gets smeared through a very small linear layer across the whole value map, and the decision region around the switch threshold empties out. The switch stops seeing the ordinary dangers. It's not a calibration problem — no threshold setting fixes it without making the robot stand still.

And I checked that this isn't just one unlucky robot model: I ran the whole pipeline on a second, independently trained policy, and the same trade-off appeared. Then I showed something even more interesting: you *can* buy back everyday safety with a more aggressive switch threshold — but the robot becomes so conservative it almost stops moving. Far-goal reach collapses from about 78 percent to 12 percent.

So the honest conclusion: online adaptation of this safety switch gives you a genuine safety-versus-usefulness trade-off — reproduced on two independent policies — and no tested fix gives you both. We didn't solve the problem. We characterized it carefully, and we showed exactly why the obvious fixes don't work. I'd love your perspective on whether this trade-off is inherent to this class of safety switches — and what you'd try next."

---

*That's the whole pitch: ~60 seconds, one idea per sentence, no internal names.*