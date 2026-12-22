# Speaker notes for ICAART 2027, Paper 82

**Alexander V. Mantzaris**

**21 slides in 6:56** with **3:04 for questions** in the ten-minute slot.

Read the first paragraph under each heading. It matches the gold Read Aloud section in the [portrait transcript](Transcript_82.pdf). The italic cues are for private use. The clock ranges include pauses, pointing and slide changes. Aim to reach Orchard by 2:52, the fable by 4:21 and the conclusions by 6:24.

## 1. Contextual Ontology Extraction and Inspection of Temporal Narrative Networks

**12 seconds**  (0:00–0:12)

I’m Alexander V. Mantzaris from the University of Central Florida. I’ll show how the timing of a reader’s question can change the network we extract from a story.

*Introduce this as an exploratory comparison of workflows. Go straight to the vase.*

## 2. Where is the Ivory Vase?

**16 seconds**  (0:12–0:28)

Suppose I ask where Jun thinks the vase is. Hill Court is the right answer. If I ask where the narrator places it, the answer changes to Elm Dock. I need both accounts, with their sources intact.

*Point to S11 and then S12. Orchard is an invented story. The second sentence does not establish what Jun knows.*

## 3. When does a relationship hold?

**17 seconds**  (0:28–0:45)

Time raises a similar problem. Nara carries the map on days two, three and four. Asking about day three selects that record. If I cut the interval to a single day, I lose part of what the source tells me.

*This is the paper’s illustrative example, separate from the model outputs. The interval [2, 5) includes 2 and excludes 5. An observation alone cannot establish duration.*

## 4. What earlier systems capture

**21 seconds**  (0:45–1:06)

TextRunner shows how to extract relationships for later queries. OWL-Time gives us a vocabulary for intervals, and GRaSP links statements to the people expressing them. RelVis helps analysts compare extractions and inspect errors against the text. I bring these ideas together to ask when the model should see the question.

*The experiment does not benchmark these systems. RelVis also distinguishes extraction errors from valid relationships missing in a reference. The named works appear on slide 21.*

## 5. Does question timing matter?

**17 seconds**  (1:06–1:23)

If an answer leaves out a location, I want to know where it disappeared. Did the model ever produce it? Did a rule discard it? I can check the original output and trace each surviving edge to the text.

*The contribution is a workflow for comparing outputs and inspecting evidence. Linked selection draws on Heer and Shneiderman. A highlighted citation alone cannot verify a claim.*

## 6. An edge with eight fields

**23 seconds**  (1:23–1:46)

By ontology, I mean the vocabulary and relationships of this particular story. Here the edge runs from the vase to Hill Court. Sentence eleven is the evidence. It gives us no dates, so both time bounds stay unspecified. The last two fields tell us whose belief this is.

*Read the fields in order. The model supplies the values. Missing fields stay missing. Null does not imply permanent validity or falsehood. A reported promise or thought establishes neither fulfillment nor the truth of its content.*

## 7. A selects from a fixed graph

**18 seconds**  (1:46–2:04)

I call method A pre-extraction. I ask for all explicit relationships once, then freeze the graph. Fixed rules select different edges for different questions. That saves model calls, but if the graph left out a location, no rule can recover it.

*Name this pre-extraction followed by fixed selection. The CPU rules never consult the references. For prose, passage-specific word lists include verbs such as catch and gnaw.*

## 8. B uses contextual extraction

**21 seconds**  (2:04–2:25)

Method B is contextual extraction. I send the full text with each question, so three questions cost three calls instead of one. B never sees A’s graph. Then I apply A’s rules to B’s saved answers. I call this B plus f.

*Count model calls per text. B never receives A’s output. B+f reuses all 15 contextual cases, including the unavailable Holmes action case, without new inference or new meaning assessments.*

## 9. Six texts and 21 model calls

**27 seconds**  (2:25–2:52)

I used three invented stories and three published passages. Counting one broad extraction per text, we get twelve calls for the stories and nine for prose. Qwen generated the records. Codex prepared reference answers and alternatives in advance, then assessed meaning against the text using a predefined rubric. Neither step had independent human review.

*Harbor and Orchard informed development. Museum varied order and relationships. The fable has 133 words, Alice 112 and Holmes 159. Qwen3-8B-AWQ ran through vLLM on one RTX 4090 with thinking disabled, temperature 0.7, top-p 0.8, top-k 20 and seed 1988649846. Replaying saved scores does not guarantee identical new generations.*

## 10. Orchard's five selected records

**18 seconds**  (2:52–3:10)

Look at the lower Orchard network. Jun carries the Copper Book, even though Vera owns it. The question asks about both relationships, so both survive. Of the fourteen original records, five remain, and the two carrying intervals keep their original dates.

*All 14 input sentences went to the model. The artwork quotes ten of them. The top graph is model output. The lower graph connects six nodes and contains exactly the selected five records.*

## 11. Whose belief is it?

**18 seconds**  (3:10–3:28)

Follow the arrows leaving the Ivory Vase. The dashed arrow to Hill Court carries Jun’s name. That tells me whose belief I’m seeing. The solid arrow to Elm Dock has no such label because the narrator supplies that location.

*Jun is the same local name as the character node. The holder and attitude are Jun and believes for S11, both null for S12. Only identical endpoint strings share a node.*

## 12. Fixed selection on three stories

**24 seconds**  (3:28–3:52)

Precision asks what fraction of predictions match. Recall asks what fraction of targets we found. F1 balances the two. In the highlighted row, all four locations match, so each score is one. Only Orchard gets any belief matches. In Harbor and Museum, whole sentences in the object field disrupt selection.

*Strict matching pairs predictions and prelisted alternatives one to one. The denominator n includes duplicate, irrelevant and unresolved predictions. With k matches and m reference targets, F1 = 2k/(n + m) for a nonzero denominator.*

## 13. What filtering changes for B

**29 seconds**  (3:52–4:21)

For Orchard locations, three of B’s five predictions matched. Filtering removed both extras, so precision reached one. We still had only three of four targets. F1 rose from about point six seven to point eight six, while recall stayed at three quarters. For beliefs, the rules discarded needed locations, and all three filtered F1 scores fell to zero.

*B had extras on every synthetic question. Filtered possession F1 reached 1.000 throughout. Filtered location F1 reached 1.000 in Harbor and Museum. Sentence-valued beliefs still failed strict matching. No parseable prose case changed strict F1 after filtering.*

## 14. The Lion and the Mouse

**19 seconds**  (4:21–4:40)

The Lion catches the Mouse and lets him go. Later, the Mouse gnaws through the rope and frees the Lion. Both methods recover that rescue. Only A preserves the earlier encounter. It covers six of eight action targets, compared with four for B.

*Point to the bottom pair, then the upper left. Strict F1 is 0.625 for A and 0.308 for B. The figure shows five of A’s eight records and all five of B’s. Scoring includes all predictions.*

## 15. What does *spare* leave out?

**18 seconds**  (4:40–4:58)

The Mouse says he’ll repay the Lion if the Lion spares him. A’s edge drops the condition in that plea. On the right, B says the Mouse ran over the Lion. The text is more precise. He ran over the Lion’s face.

*The tilde marks partial support. The plus sign marks supported meaning. B’s passive “caught by” is supported by S4 even though the fixed alternatives omit that wording.*

## 16. Alice's question about books

**21 seconds**  (4:58–5:19)

Alice wonders what use a book has without pictures or conversations. B captures the point of her question in one statement. The reference divides the idea differently. Neither method earns a strict match on the claims question, yet B preserves three of the four target meanings. A preserves one.

*Point to the green thought edge. A single record may cover several targets. The figure displays two of B’s three claim records, and two of its five action records. Both independent requests received the complete excerpt.*

## 17. Who read the book?

**18 seconds**  (5:19–5:37)

Alice peeps into the book. Her sister is reading it. B cites the right sentence for both actions and attributes both to Alice. Below, I can’t tell whether B has turned Alice’s thoughts about making a daisy-chain into a decision.

*Follow the red reading edge, then the purple question mark. The participant error is unsupported. The daisy-chain reading remains unresolved and receives no full coverage credit.*

## 18. Strict scores and prose coverage

**25 seconds**  (5:37–6:02)

A leads on fable actions, while B covers more of Alice’s claims. Seven of nine prose responses parsed. In Holmes, extra closing braces invalidated A’s shared extraction, costing us both answers. B’s action response failed too. Those three scores are unavailable. B’s claims answer parsed, but matched none of its targets.

*Seven of nine prose calls parsed. NA means parse failure, never zero. The parseable B claims answer for Holmes has one partial and two unresolved records, with 0/5 coverage. A valid response needs a JSON facts list, unique keys and standard JSON values. Neither batch used the allowed trailing-comma repair.*

## 19. What the scores measure

**22 seconds**  (6:02–6:24)

Strict matching checks the relationship, evidence, time and attribution together. A valid phrase outside the accepted list can fail. Coverage counts meanings preserved in full. All seventy-nine records we could trace to explicitly timed sources kept their intervals. Even irrelevant records counted, while missing relationships never entered that calculation.

*Only emitted records with identifiable, explicitly timed sources enter the 79/79 result. The synthetic matcher treats omitted nullable fields as unspecified. Prose matching requires all eight fields. Assessment of meaning never changes strict scores.*

## 20. What each method preserved

**21 seconds**  (6:24–6:45)

I can reuse A’s graph across questions, and it preserved more fable actions. B took a fresh call each time and captured more of Alice’s thoughts. Six texts and one model can’t establish a general winner. I’d test longer, unseen stories with independent annotators, repeated runs and other systems.

*The analysis is descriptive. Stories and outputs overlap across questions. Passage-specific filters, one model and one seed limit generalization. Local names and missing relative times can leave the network incomplete or inconsistent.*

## 21. Selected references

**11 seconds**  (6:45–6:56)

For Jun, the vase is in Hill Court. For the narrator, it’s in Elm Dock. Thank you. I’m happy to take questions.

*Leave this page visible for discussion. The five titles link to the sources recorded in the manuscript bibliography.*
