// Topic 1 — Math for AI.
// Diagnostic (in chat): knew dot product + chain rule; everything else new; learner is new to ML.
// So: start from zero, define every term, keep the known topics as full refreshers, add worked examples + code.
const R = String.raw;

export default {
  id: 'math-for-ai',
  startAt: 0,
  title: 'Math for AI',
  summary: 'The six ideas under every LLM, taught from zero: vectors, matrices, derivatives, probability, information theory and optimisation — each with worked numbers, code and an interactive lab.',

  sections: [
  /* ------------------------------------------------------------------ 0 */
  {id:'bigpicture', title:'The big picture', status:'new',
   hook:'Before any formula: what is an LLM actually doing, and where does each kind of math show up?',
   blocks:[
    {h:'What a language model does', html:R`
      <p>A <b>language model</b> is a function that reads some text and outputs <b>a probability for every possible next piece of text</b>. That is all. Chat, code generation and "reasoning" are built by repeating this one step: predict the next piece, append it, predict again.</p>
      <p>Text is chopped into <b>tokens</b> (roughly word fragments: <code>"unhappiness"</code> → <code>"un"</code>, <code>"happi"</code>, <code>"ness"</code>). The model has a fixed list of all tokens it knows, the <b>vocabulary</b> (typically 30,000–200,000 entries).</p>
      <p>Computers can't do arithmetic on words, so everything is turned into numbers, then processed with maths. Here is the whole journey — click through the stages (or press Play) to see what happens to your example sentence at each one:</p>`},
    {lab:'pipeline'},
    {kind:'example', h:'One training step, with real numbers', html:R`
      <p>Input text: <code>The cat sat on the ___</code>. The true next word in the training data is <code>mat</code>. Suppose the model currently outputs these probabilities:</p>
      <table><tr><th>token</th><th>mat</th><th>sofa</th><th>roof</th><th>moon</th></tr><tr><td>probability</td><td>0.55</td><td>0.25</td><td>0.15</td><td>0.05</td></tr></table>
      <p>Score ("loss") for this prediction is $-\ln P(\text{correct token}) = -\ln 0.55 \approx 0.60$. Had the model given <code>mat</code> only 0.05, the loss would be $-\ln 0.05 \approx 3.0$ — five times worse. Training means: <em>nudge the model's numbers so the loss goes down, over many millions of examples</em>.</p>`},
    {h:'The training loop, in pseudocode', html:R`
      <p>Every deep-learning system, from a toy to GPT, is this loop. Each line is a section of this page:</p>
      ~~~pseudo
for each batch of text in the dataset:
    probs = model(batch.input)                 # forward pass: matrices + softmax   (sections 1, 2, 4)
    loss  = -log(probs[correct next token])    # cross-entropy                       (section 5)
    grads = backpropagate(loss)                # chain rule, gradient of the loss    (section 3)
    weights = weights - learning_rate * grads  # gradient descent                    (section 6)
~~~`},
    {h:'Going deeper: generation is the same step in a loop', html:R`
      <p>Everything above describes <i>one</i> prediction. To produce a whole reply, the model feeds its own output back in — this is called <b>autoregressive</b> generation:</p>
      ~~~pseudo
tokens = tokenize(prompt)
repeat until end-of-text or max length:
    probs = model(tokens)             # one probability per vocabulary token
    next  = sample(probs)             # pick one (section 4)
    tokens = tokens + [next]          # the output becomes part of the next input
return detokenize(tokens)
~~~
      <p><b>Why is "predict the next token" enough to get useful behaviour?</b> To predict text well across the internet's worth of writing, a model has to pick up grammar, facts, code syntax and patterns of reasoning, because all of them make the next word more predictable. Scale matters: GPT-3 had 175 billion parameters and was trained on roughly 300 billion tokens; every one of those tokens was a "predict the next one, then correct yourself" exercise.</p>
      <div class="callout"><b>Keep in mind:</b> the model is trained to be <i>probable</i>, not <i>true</i>. That single fact explains hallucinations and why later topics (post-training, RAG, evals) exist.</div>`},
   ],
   terms:[
    ['Model','A function with adjustable numbers inside. Same code, different numbers = different behaviour.'],
    ['Parameters / weights','Those adjustable numbers. GPT-class models have billions of them.'],
    ['Training','Repeatedly adjusting the parameters so predictions on known text get better.'],
    ['Inference','Using the trained model (fixed parameters) to generate new text.'],
    ['Loss','One number: how wrong the model was. Lower is better. Training minimises it.'],
    ['Token / vocabulary','A text piece / the model\'s fixed list of all pieces.'],
    ['Embedding','The list of numbers (a vector) that represents a token.'],
    ['Gradient','Tells us, for every parameter, which direction reduces the loss.']],
   takeaways:[
    'An LLM predicts a probability for every possible next token — nothing more mysterious than that.',
    'Math appears as: vectors (represent), matrices (transform), probability (output), loss (score), calculus (direction to improve), optimisation (take the step).',
    'Training = a loop of predict → score → find direction → nudge, repeated at enormous scale.'],
   links:[['3Blue1Brown — But what is a neural network?','https://www.3blue1brown.com/lessons/neural-networks'],['Andrej Karpathy — Intro to Large Language Models (video)','https://www.youtube.com/watch?v=zjkBMFhNj_g']],
   check:[
    ['A model gives the correct next token probability 0.25. Compute the loss $-\\ln p$.', R`<p>$-\ln 0.25 = \ln 4 \approx 1.386$.</p><p>Sanity check against the example above: 0.55 → 0.60, 0.05 → 3.0. Lower probability on the right answer → bigger loss, and 0.25 sits in between. ✓</p>`],
    ['In your own words: what is the difference between training and inference?', R`<p><b>Training</b> changes the model's parameters to reduce loss (needs the correct answers and gradients). <b>Inference</b> keeps parameters frozen and just runs the forward pass to produce probabilities, then picks/samples a token.</p>`]]},

  /* ------------------------------------------------------------------ 1 */
  {id:'vectors', title:'Vectors & similarity', status:'partial',
   hook:'A vector is how a computer holds "meaning". Similar meaning becomes "points in a similar direction" — and the dot product and cosine measure that.',
   blocks:[
    {h:'What is a vector?', html:R`
      <p>A <b>vector</b> is just an ordered list of numbers. You can think of it three equivalent ways:</p>
      <ul><li><b>a list</b>: $[3,\,4]$</li><li><b>a point</b> in space: 3 steps right, 4 steps up</li><li><b>an arrow</b> from the origin to that point (it has a direction and a length)</li></ul>
      <p>Anything can be described by a vector of features. A flat: <code>[bedrooms, bathrooms, area_m²] = [2, 1, 65]</code>. A word, in a language model: <code>"cat" → [0.21, −0.80, 0.05, … ]</code> with, say, 768 numbers. That list is its <b>embedding</b>. The numbers are learned during training so that words used in similar contexts get similar vectors.</p>
      <p>Two operations you need:</p>
      <ul><li><b>Add</b>: $[1,2]+[3,1]=[4,3]$ — add matching entries. Geometrically, walk along the first arrow, then along the second; the <b>resultant</b> $\mathbf{a}+\mathbf{b}$ is the single arrow from the start to where you end up (the green arrow in the lab below). It is the combined effect of both.</li><li><b>Scale</b>: $2\cdot[1,2]=[2,4]$ — same direction, twice as long.</li></ul>
      <p><b>Why adding matters in LLMs:</b> a Transformer keeps one vector per token and repeatedly <i>adds</i> updates to it ("residual connections": $\mathbf{x}\leftarrow\mathbf{x}+f(\mathbf{x})$): each layer nudges the vector rather than replacing it. Another consequence of vector arithmetic: learned word vectors support arithmetic on meaning, e.g. $\mathbf{king}-\mathbf{man}+\mathbf{woman}\approx\mathbf{queen}$.</p>
      ~~~python
import numpy as np
a = np.array([1, 2])
b = np.array([3, 1])
print(a + b)     # element-wise add
print(2 * a)     # scale
~~~
      ~~~out
[4 3]
[2 4]
~~~`},
    {h:'The dot product', html:R`
      <p>The <b>dot product</b> combines two same-length vectors into <em>one number</em>: multiply matching entries, then add.</p>
      $$\mathbf{a}\cdot\mathbf{b}=\sum_{i=1}^{n} a_i\,b_i = a_1b_1+a_2b_2+\dots+a_nb_n$$
      <p class="hint">Read $\sum_{i=1}^{n}$ as "add up the following for $i=1$ up to $n$" — it's a for-loop that accumulates a total.</p>
      <p><b>Worked:</b> $[1,2,3]\cdot[4,0,-1] = 1\cdot4+2\cdot0+3\cdot(-1)=4+0-3=\mathbf{1}$.</p>
      <p>There is a second, geometric view of the same number:</p>
      $$\mathbf{a}\cdot\mathbf{b}=\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert\cos\theta$$
      <p>where $\theta$ is the angle between the arrows. So the sign tells you about direction:</p>
      <table><tr><th>angle</th><th>$\cos\theta$</th><th>dot product</th><th>meaning</th></tr>
      <tr><td>0° (same way)</td><td>1</td><td>large positive</td><td>aligned / similar</td></tr>
      <tr><td>90°</td><td>0</td><td>0</td><td>perpendicular / unrelated</td></tr>
      <tr><td>180° (opposite)</td><td>−1</td><td>large negative</td><td>opposed</td></tr></table>
      <div class="callout"><b>In LLMs:</b> the dot product is the engine of <i>attention</i>: a "query" vector is dotted with every "key" vector; a bigger dot product = pay more attention to that token. It's also what a neural-network neuron computes: $\mathbf{w}\cdot\mathbf{x}+b$.</div>`},
    {h:'What the dot product really measures: a shadow', html:R`
      <p>The formula $\sum a_ib_i$ looks arbitrary. Here is the picture behind it. Shine a light straight down onto the line along $\mathbf{b}$: $\mathbf{a}$ casts a <b>shadow</b> (its <i>projection</i>) on that line. The dot product is that shadow's length, multiplied by $\lVert\mathbf{b}\rVert$:</p>
      $$\mathbf{a}\cdot\mathbf{b}=\underbrace{\lVert\mathbf{a}\rVert\cos\theta}_{\text{shadow of }\mathbf{a}\text{ on }\mathbf{b}}\ \times\ \lVert\mathbf{b}\rVert$$
      <ul><li><b>Pointing the same way</b> → long shadow → big positive number.</li><li><b>Perpendicular</b> → no shadow at all → 0. (Nothing of $\mathbf{a}$ points along $\mathbf{b}$.)</li><li><b>Opposite way</b> → the shadow lands behind the origin → negative.</li></ul>
      <p><b>Worked:</b> $\mathbf{a}=[4,3]$, $\mathbf{b}=[2,0]$ (a horizontal arrow of length 2). The shadow of $\mathbf{a}$ on the x-axis is its x-part, 4. So $\mathbf{a}\cdot\mathbf{b}=4\times2=8$. Check with the formula: $4\cdot2+3\cdot0=8$ ✓.</p>
      <p><b>A second one, with the resultant.</b> $\mathbf{a}=[3,1]$, $\mathbf{b}=[1,2]$. Then $\mathbf{a}+\mathbf{b}=[4,3]$ (length 5). $\mathbf{a}\cdot\mathbf{b}=3\cdot1+1\cdot2=5$. $\lVert\mathbf{b}\rVert=\sqrt5\approx2.236$, so the shadow of $\mathbf{a}$ on $\mathbf{b}$ is $5/\sqrt5\approx2.236$, and $\cos\theta=5/(\sqrt{10}\sqrt5)\approx0.707$, i.e. $\theta=45^\circ$. Those are the numbers the lab shows at its starting position.</p>
      <div class="analogy"><b>Picture it:</b> $\mathbf{b}$ asks a question — "how much of you points in my direction?" — and the dot product is the answer, scaled by how loudly ($\lVert\mathbf{b}\rVert$) the question is asked. If $\mathbf{b}$ has length 1 (a <i>unit vector</i>), the dot product is <i>exactly</i> the shadow length: a pure "how much of $\mathbf{a}$ lies in direction $\mathbf{b}$" reading.</div>
      <div class="callout"><b>In LLMs:</b> a neuron computes $\mathbf{w}\cdot\mathbf{x}$: it asks "how much does this input point in the direction I have learned to detect?". A neuron whose $\mathbf{w}$ points toward a "past-tense verb" direction fires strongly on inputs that do. Attention does the same between a query and each key.</div>
      <p>Use the lab: drag <b>a</b> and <b>b</b>, watch the red shadow and the green resultant, and press the buttons to make the vectors parallel, perpendicular, or give <b>b</b> three times the length (the dot product triples, the angle doesn't change).</p>`},
    {lab:'vec'},
    {h:'Length (norm)', html:R`
      <p>The <b>norm</b> of a vector is its length — Pythagoras generalised to any number of dimensions:</p>
      $$\lVert\mathbf{a}\rVert=\sqrt{a_1^2+a_2^2+\dots+a_n^2}=\sqrt{\mathbf{a}\cdot\mathbf{a}}$$
      <p><b>Worked:</b> $\lVert[3,4]\rVert=\sqrt{9+16}=5$ (the 3-4-5 triangle). Dividing a vector by its norm gives a <b>unit vector</b> (length 1) pointing the same way.</p>
      ~~~python
np.linalg.norm([3, 4])        # 5.0
v = np.array([3, 4])
v / np.linalg.norm(v)         # array([0.6, 0.8])  -> a unit vector
~~~`},
    {h:'Why length matters (and when it should not)', html:R`
      <p>Every vector carries two separate pieces of information:</p>
      <ul><li><b>Direction</b> — <i>what</i> it is about (which features, which meaning).</li><li><b>Length</b> — <i>how much</i> of it there is: intensity, frequency, confidence, or just document size.</li></ul>
      <p>The dot product mixes the two: it is large when vectors are aligned <i>or</i> when either is long. Sometimes that is what you want and sometimes it is a bug:</p>
      <table><tr><th>situation</th><th>length means…</th><th>so you should…</th></tr>
      <tr><td>word counts of a document</td><td>how long the document is</td><td>ignore it → use cosine</td></tr>
      <tr><td>comparing meanings of two sentences</td><td>mostly noise</td><td>ignore it → use cosine</td></tr>
      <tr><td>attention scores (query·key)</td><td>can carry "how strongly this token insists"</td><td>keep it (dot product), but rescale (below)</td></tr>
      <tr><td>star ratings $[5,5,4]$ vs $[1,1,1]$</td><td>how generous the rater is</td><td>depends: cosine says "same taste", dot product says "very different enthusiasm"</td></tr></table>
      <p><b>Length grows with dimension.</b> Add up more terms and the total gets bigger. Measured over 20,000 random vector pairs, the typical size of a dot product is about 1.4 in 2 dimensions, 8.0 in 64 dimensions and 27.6 in 768 dimensions — it grows like $\sqrt{d}$. Huge scores break softmax (one entry takes all the probability), so Transformers divide attention scores by $\sqrt{d}$: the "scaled" in <i>scaled dot-product attention</i>.</p>
      $$\text{score}=\frac{\mathbf{q}\cdot\mathbf{k}}{\sqrt{d}}$$
      <p class="hint">Attention is covered properly in the Transformers topic. For now: dot products carry length, and length can be tamed by dividing.</p>`},
    {h:'Cosine similarity: comparing direction, ignoring length', html:R`
      <p><b>The problem.</b> Suppose "cat" and "kitten" mean nearly the same thing, but one appears in a longer document so its vector is 10× longer. The raw dot product is inflated by length and would call them "very similar", even for vectors that point somewhere different. We want a measure of <i>direction only</i>.</p>
      <p><b>The fix.</b> Rearrange the geometric formula above to solve for $\cos\theta$:</p>
      $$\cos\theta=\frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}$$
      <p>Dividing by both lengths cancels the length effect. The result is always between −1 and 1:</p>
      <table><tr><th>value</th><th>meaning</th></tr><tr><td>1</td><td>same direction (as similar as possible)</td></tr><tr><td>0</td><td>perpendicular: unrelated</td></tr><tr><td>−1</td><td>exactly opposite</td></tr></table>
      <p class="hint">Another way to say it: cosine similarity is the dot product of the two vectors <i>after</i> scaling each to length 1.</p>`},
    {kind:'example', h:'Three cosine calculations, by hand', html:R`
      <p><b>1.</b> $\mathbf{a}=[1,2],\ \mathbf{b}=[2,1]$. Dot: $1\cdot2+2\cdot1=4$. Norms: $\sqrt5$ and $\sqrt5$, product $=5$. So $\cos\theta=4/5=\mathbf{0.8}$, an angle of about $36.9^\circ$ — fairly similar.</p>
      <p><b>2.</b> $\mathbf{a}=[3,4],\ \mathbf{b}=[4,-3]$. Dot: $12-12=0$. So $\cos\theta=\mathbf{0}$: exactly perpendicular, unrelated.</p>
      <p><b>3. Length doesn't matter.</b> $\mathbf{a}=[1,0],\ \mathbf{b}=[10,0]$. Dot $=10$ (big!), but norms are 1 and 10, so $\cos\theta=10/10=\mathbf{1}$: identical direction.</p>
      ~~~python
def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

print(cosine([1, 2], [2, 1]))     # case 1
print(cosine([3, 4], [4, -3]))    # case 2
print(cosine([1, 0], [10, 0]))    # case 3
~~~
      ~~~out
0.7999999999999998
0.0
1.0
~~~
      <p class="hint">(The 0.7999…98 is ordinary floating-point rounding: computers store decimals approximately.)</p>`},
    {kind:'example', h:'Short vs long documents: why raw dot product misleads', html:R`
      <p>Vocabulary: <code>[cat, dog, pizza]</code>. Each document becomes a vector of word counts. Query: "cat dog" $=[1,1,0]$.</p>
      <table><tr><th>document</th><th>vector</th><th>length</th><th>dot with query</th><th>cosine</th></tr>
      <tr><td>A: short pet note</td><td>[2, 1, 0]</td><td>2.24</td><td>3</td><td><b>0.949</b></td></tr>
      <tr><td>B: same note repeated 10×</td><td>[20, 10, 0]</td><td>22.36</td><td>30</td><td><b>0.949</b></td></tr>
      <tr><td>C: long pizza review mentioning a cat</td><td>[8, 0, 40]</td><td>40.79</td><td>8</td><td><b>0.139</b></td></tr></table>
      <p><b>By dot product</b> the ranking is B (30) > C (8) > A (3): the long pizza review beats the short pet note simply because it is long. <b>By cosine</b>, A and B tie at 0.949 (identical proportions of words, so "about the same thing") and C is far behind (0.139) because most of its words point at "pizza". Cosine ranks what we actually care about.</p>
      ~~~python
q = np.array([1, 1, 0])
docs = {"A": [2, 1, 0], "B": [20, 10, 0], "C": [8, 0, 40]}
for name, d in docs.items():
    d = np.array(d)
    print(name, q @ d, round(cosine(q, d), 3))
~~~
      ~~~out
A 3 0.949
B 30 0.949
C 8 0.139
~~~`},
    {lab:'embed'},
    {h:'What does a cosine value mean in practice?', html:R`
      <p>A cosine is only meaningful relative to other scores from the same model. A rough reading for modern text-embedding models (it varies by model, so check the distribution on your own data):</p>
      <table><tr><th>cosine</th><th>typical reading</th></tr>
      <tr><td>0.8–1.0</td><td>near-duplicates / paraphrases</td></tr><tr><td>0.5–0.8</td><td>clearly related topic</td></tr><tr><td>0.2–0.5</td><td>loosely related</td></tr><tr><td>≈ 0</td><td>unrelated</td></tr></table>
      <p><b>High dimensions behave strangely.</b> In 2-D, two random arrows often point somewhat alike. In 768-D they almost never do: random vectors are nearly always close to perpendicular. Over 20,000 random pairs, the typical spread of cosine values is <b>0.705</b> in 2-D, <b>0.126</b> in 64-D and only <b>0.036</b> in 768-D (roughly $1/\sqrt{d}$). So in 768-D a cosine of 0.3 is a <i>strong</i> signal, about 8 standard deviations from chance, while in 2-D it would mean nothing. This is why embeddings with hundreds of dimensions can keep thousands of concepts apart.</p>
      <p>Two cautions: cosine does not say <i>which</i> features matched, and it measures topical closeness, not truth. "I love it" and "I hate it" often still score high, because they are about the same thing.</p>`},
    {h:'Putting it to work: semantic search', html:R`
      <p>This is how search over meaning (and the "retrieval" in RAG) works. Embed every document once; at query time embed the query and pick the closest documents:</p>
      ~~~pseudo
doc_vectors = [embed(doc) for doc in documents]     # computed once, stored
q = embed("how do I reset my password?")

scores = [cosine(q, d) for d in doc_vectors]
return documents with the top-k highest scores
~~~
      <p><b>Speed trick:</b> if you rescale every vector to length 1 in advance, the denominator becomes 1, so cosine similarity equals the plain dot product — and scoring all documents is one fast matrix multiplication (next section).</p>
      <p>A note on dimensions: our drawings use 2 numbers; real embeddings use 768–12,288. Nothing changes except that you can't draw them. The formulas are identical.</p>`}
   ],
   terms:[
    ['Vector','Ordered list of numbers; a point or arrow.'],
    ['Embedding','A learned vector representing a token, word or document.'],
    ['Dot product','Multiply matching entries and sum → one number. Large when aligned.'],
    ['Norm','Length of a vector, $\\sqrt{\\sum a_i^2}$.'],
    ['Cosine similarity','Dot product divided by both norms: direction-only similarity in $[-1,1]$.'],
    ['Unit vector','A vector with norm 1.']],
   takeaways:[
    'Embeddings turn meaning into geometry: similar meaning ⇒ similar direction.',
    'Dot product mixes direction and length; cosine similarity removes length and keeps direction.',
    'Normalise to length 1 and cosine = dot product, which makes large-scale search fast.'],
   links:[['3Blue1Brown — Dot products and duality','https://www.3blue1brown.com/lessons/dot-products'],['3Blue1Brown — Vectors','https://www.3blue1brown.com/lessons/vectors'],['Immersive Linear Algebra — the dot product','http://immersivemath.com/ila/ch03_dotproduct/ch03.html'],['Wikipedia — Cosine similarity','https://en.wikipedia.org/wiki/Cosine_similarity'],['Jay Alammar — The Illustrated Word2vec','https://jalammar.github.io/illustrated-word2vec/']],
   check:[
    ['Compute $[1,2,3]\\cdot[4,0,-1]$.', R`<p>Multiply matching entries: $1\cdot4=4$, $2\cdot0=0$, $3\cdot(-1)=-3$. Add: $4+0-3=\mathbf{1}$.</p>`],
    ['What is the cosine similarity of $[1,1]$ and $[1,-1]$? What does it mean?', R`<p>Dot: $1\cdot1+1\cdot(-1)=0$. Norms: $\sqrt2\cdot\sqrt2=2$. So $\cos\theta=0/2=\mathbf{0}$ → perpendicular, i.e. <b>unrelated</b> directions (90°).</p>`],
    ['$\\mathbf{a}=[2,4]$ and $\\mathbf{b}=[1,2]$ have different lengths. Are they similar?', R`<p>Dot: $2+8=10$. Norms: $\sqrt{20}$ and $\sqrt5$; product $=\sqrt{100}=10$. $\cos\theta=10/10=\mathbf{1}$ → <b>same direction</b>. $\mathbf a$ is just $2\mathbf b$. Cosine ignores length, so they count as maximally similar.</p>`],
    ['$\\mathbf{a}=[3,1]$, $\\mathbf{b}=[1,2]$. Find $\\mathbf{a}+\\mathbf{b}$, the shadow length of $\\mathbf{a}$ on $\\mathbf{b}$, and the dot product. How does the dot product change if $\\mathbf{b}$ becomes $[3,6]$?', R`<p>$\mathbf{a}+\mathbf{b}=[4,3]$. Dot product $=3\cdot1+1\cdot2=5$. $\lVert\mathbf{b}\rVert=\sqrt5$, so shadow $=5/\sqrt5\approx2.236$.</p><p>With $\mathbf{b}'=[3,6]=3\mathbf{b}$: dot $=3\cdot3+1\cdot6=15$ — three times bigger, because $\lVert\mathbf{b}'\rVert$ is three times bigger while the shadow of $\mathbf{a}$ onto that direction is unchanged (still 2.236). The cosine stays $0.707$: direction didn't change.</p>`],
    ['Why do search systems often normalise embeddings to length 1?', R`<p>For unit vectors, $\lVert\mathbf a\rVert\lVert\mathbf b\rVert=1$, so $\cos\theta=\mathbf a\cdot\mathbf b$. Scoring then needs only dot products, which the hardware does extremely quickly (one matrix multiply for all documents).</p>`]]},

  /* ------------------------------------------------------------------ 2 */
  {id:'matrices', title:'Matrices & transformations', status:'new',
   hook:'Every layer of a neural network is a matrix multiplication. A matrix is a machine that turns one vector into another.',
   blocks:[
    {h:'What is a matrix?', html:R`
      <p>A <b>matrix</b> is a rectangular grid of numbers. It has $m$ rows and $n$ columns (an "$m\times n$ matrix"). Think of it as a stack of vectors: each row is one vector.</p>
      $$A=\begin{bmatrix}2&0\\1&3\end{bmatrix}\qquad\text{(2 rows, 2 columns)}$$
      <p><b>Matrix times vector</b> ($A\mathbf{x}$): each output number is the <i>dot product of one row with $\mathbf{x}$</i>.</p>
      $$\begin{bmatrix}2&0\\1&3\end{bmatrix}\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}2\cdot1+0\cdot2\\ 1\cdot1+3\cdot2\end{bmatrix}=\begin{bmatrix}2\\7\end{bmatrix}$$
      <p>There is an equivalent <b>column view</b> that is great for intuition: the result is a mix of the matrix's columns, weighted by the entries of $\mathbf{x}$: $1\cdot\begin{bmatrix}2\\1\end{bmatrix}+2\cdot\begin{bmatrix}0\\3\end{bmatrix}=\begin{bmatrix}2\\7\end{bmatrix}$ ✓.</p>`},
    {lab:'matvec'},
    {h:'A matrix moves space', html:R`
      <div class="analogy"><b>Picture it:</b> draw a grid on a rubber sheet. A matrix stretches, rotates, flips or shears the whole sheet at once. Grid lines stay straight and evenly spaced, and the origin stays put.</div>
      <p>To know what a matrix does to <i>every</i> point, you only need to know where the two basis arrows $\hat{\imath}=(1,0)$ and $\hat{\jmath}=(0,1)$ land: they land on the matrix's <b>first and second columns</b>. In the lab below, the green arrow is the first column and the red arrow the second.</p>
      <table><tr><th>effect</th><th>matrix</th><th>what happens to (1,0) and (0,1)</th></tr>
      <tr><td>rotate 90° ↺</td><td>$\begin{bmatrix}0&-1\\1&0\end{bmatrix}$</td><td>(1,0)→(0,1), (0,1)→(−1,0)</td></tr>
      <tr><td>stretch ↔ / squash ↕</td><td>$\begin{bmatrix}2&0\\0&0.5\end{bmatrix}$</td><td>x doubled, y halved</td></tr>
      <tr><td>shear ⇗</td><td>$\begin{bmatrix}1&1\\0&1\end{bmatrix}$</td><td>(0,1)→(1,1): leans the grid</td></tr></table>`},
    {lab:'mat'},
    {kind:'example', h:'A neural-network layer is exactly this', html:R`
      <p>A <b>layer</b> that turns 3 input numbers into 2 output numbers computes $\mathbf{y}=W\mathbf{x}+\mathbf{b}$. $W$ (a $2\times3$ matrix) and $\mathbf b$ are the learned <b>weights</b>.</p>
      $$W=\begin{bmatrix}0.5&-1&2\\1&0&0.5\end{bmatrix},\ \ \mathbf{x}=\begin{bmatrix}1\\2\\3\end{bmatrix},\ \ \mathbf{b}=\begin{bmatrix}0.1\\-0.2\end{bmatrix}$$
      <p>Row 1: $0.5\cdot1-1\cdot2+2\cdot3=4.5$, plus $0.1$ → $4.6$. Row 2: $1\cdot1+0\cdot2+0.5\cdot3=2.5$, minus $0.2$ → $2.3$. So $\mathbf{y}=[4.6,\,2.3]$.</p>
      ~~~python
W = np.array([[0.5, -1, 2],
              [1.0,  0, 0.5]])
x = np.array([1, 2, 3])
b = np.array([0.1, -0.2])
y = W @ x + b          # '@' is matrix multiplication
print(y)
~~~
      ~~~out
[4.6 2.3]
~~~
      <p>This layer has $2\times3+2=8$ parameters. A layer in a modern LLM maps e.g. 4096 numbers to 4096 numbers: $4096\times4096\approx16.8$ <b>million</b> weights in one matrix. Training adjusts all of them.</p>
      <div class="callout"><b>Why not just one huge matrix?</b> Stacking matrices alone collapses into a single matrix (matrix after matrix is still a matrix). Networks put a simple non-linear function (like ReLU, "max(0, x)") between layers, which is what lets them learn curved, complex patterns — you'll meet this in Deep Learning.</div>`},
    {h:'Shapes and matrix × matrix', html:R`
      <p><b>Shape rule</b> (the single most useful debugging fact in ML): you can multiply an $(m\times n)$ matrix by an $(n\times p)$ matrix — the inner numbers must match — and you get $(m\times p)$.</p>
      $$\underbrace{(32\times768)}_{\text{32 token vectors}}\ \cdot\ \underbrace{(768\times3072)}_{\text{weights}}\ =\ (32\times3072)$$
      <p>Multiplying matrices means <b>applying one transformation after another</b>. Order matters: $AB\neq BA$ in general. With $A=\begin{bmatrix}1&1\\0&1\end{bmatrix}$, $B=\begin{bmatrix}1&0\\1&1\end{bmatrix}$: $AB=\begin{bmatrix}2&1\\1&1\end{bmatrix}$ but $BA=\begin{bmatrix}1&1\\1&2\end{bmatrix}$.</p>
      <p>Handy bits: the <b>transpose</b> $A^{\top}$ flips rows and columns; the <b>identity</b> $I$ (1s on the diagonal) leaves any vector unchanged.</p>
      ~~~python
X = np.random.randn(32, 768)      # 32 tokens, 768 numbers each
W = np.random.randn(768, 3072)
print((X @ W).shape)
~~~
      ~~~out
(32, 3072)
~~~
      <p>Processing all 32 tokens at once as a single matrix multiplication is why GPUs (built for exactly this) make LLMs feasible.</p>`},
    {h:'Determinant: how much area scales', html:R`
      <p>When a matrix transforms space, the unit square becomes a parallelogram. The factor by which area changes is the <b>determinant</b>. For a $2\times2$ matrix:</p>
      $$\det\begin{bmatrix}a&b\\c&d\end{bmatrix}=ad-bc$$
      <table><tr><th>matrix</th><th>det</th><th>meaning</th></tr>
      <tr><td>$\begin{bmatrix}2&0\\0&3\end{bmatrix}$</td><td>$6$</td><td>areas become 6× bigger</td></tr>
      <tr><td>rotation</td><td>$1$</td><td>area unchanged</td></tr>
      <tr><td>mirror flip</td><td>$-1$</td><td>area unchanged, orientation flipped</td></tr>
      <tr><td>$\begin{bmatrix}1&1\\1&1\end{bmatrix}$</td><td>$0$</td><td>everything flattened onto a line</td></tr></table>
      <p><b>det = 0</b> means space was squashed to a lower dimension — information is destroyed, so the transformation cannot be undone (the matrix has no inverse). Try "Collapse" in the lab above.</p>`},
    {h:'Eigenvectors: the directions a matrix does not turn', html:R`
      <p>Most arrows get rotated by a matrix. Special arrows only get <b>stretched or shrunk</b>, staying on the same line. They are <b>eigenvectors</b>; the stretch factor is the <b>eigenvalue</b> $\lambda$.</p>
      $$A\mathbf{v}=\lambda\mathbf{v}$$
      <p><b>Worked:</b> $A=\begin{bmatrix}2&1\\1&2\end{bmatrix}$.</p>
      <ul><li>$A\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}3\\3\end{bmatrix}=\mathbf{3}\begin{bmatrix}1\\1\end{bmatrix}$ → eigenvector $(1,1)$, eigenvalue 3.</li>
      <li>$A\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}1\\-1\end{bmatrix}=\mathbf{1}\begin{bmatrix}1\\-1\end{bmatrix}$ → eigenvector $(1,-1)$, eigenvalue 1.</li></ul>
      <p>How to find them: solve $\det(A-\lambda I)=0$. Here $(2-\lambda)^2-1=0\Rightarrow\lambda=1\text{ or }3$ ✓. In the lab, press "Symmetric" ($A$ above): the dashed lines are these two perpendicular axes, along which the plane is simply stretched by 3× and 1×.</p>
      ~~~python
A = np.array([[2, 1], [1, 2]])
values, vectors = np.linalg.eig(A)
print(values)      # eigenvalues
~~~
      ~~~out
[3. 1.]
~~~
      <div class="callout"><b>In LLMs/ML:</b> PCA (used to plot embeddings in 2-D) finds the eigenvectors of the data's covariance matrix: the directions along which the data varies most.</div>`},
    {h:'SVD, rank and low-rank approximation', html:R`
      <p>Any matrix (even non-square) can be written as <b>rotate → stretch along axes → rotate</b>:</p>
      $$A=U\,\Sigma\,V^{\top}$$
      <p>$\Sigma$ is a diagonal matrix of non-negative <b>singular values</b>, sorted biggest first. They say how much each direction matters. The number of non-zero singular values is the matrix's <b>rank</b>. Keeping only the top $k$ values gives the best possible rank-$k$ approximation: a compressed version that keeps the important structure.</p>
      ~~~python
u = np.array([[1], [2], [3]])      # 3x1
v = np.array([[1, 0, 2, 1]])       # 1x4
A = u @ v                          # 3x4, built from one outer product -> rank 1
print(np.linalg.matrix_rank(A))
print(np.linalg.svd(A)[1].round(3))   # singular values
~~~
      ~~~out
1
[9.165 0.    0.   ]
~~~
      <div class="callout"><b>In LLMs:</b> <b>LoRA</b> fine-tuning. Instead of updating all $4096\times4096=16{,}777{,}216$ weights, learn a low-rank change $BA$ with $B$ of shape $4096\times8$ and $A$ of shape $8\times4096$: only $2\cdot4096\cdot8=65{,}536$ numbers, i.e. <b>0.39%</b> of the original.</div>`},
    {kind:'example', h:'Going deeper: why layers need a non-linear step', html:R`
      <p>Stacking matrices alone gains nothing: applying $A$ then $B$ is the same as applying the single matrix $BA$. Take $A=\begin{bmatrix}1&1\\0&1\end{bmatrix}$, $B=\begin{bmatrix}2&0\\0&1\end{bmatrix}$, $\mathbf{x}=[1,2]$. Then $B(A\mathbf{x})=B[3,2]=[6,2]$, and $BA=\begin{bmatrix}2&2\\0&1\end{bmatrix}$ gives $(BA)\mathbf{x}=[6,2]$ — identical. A hundred linear layers collapse into one.</p>
      <p>The fix is a cheap bend between layers, e.g. <b>ReLU</b>: $\text{ReLU}(z)=\max(0,z)$ applied to each entry (negatives become 0). With $W_1=\begin{bmatrix}1&-2\\0&1\end{bmatrix}$, $W_2=\begin{bmatrix}1&1\\1&0\end{bmatrix}$ and the same $\mathbf{x}=[1,2]$:</p>
      <table><tr><th></th><th>step by step</th><th>result</th></tr>
      <tr><td>no ReLU</td><td>$W_1\mathbf{x}=[-3,2]$, then $W_2[-3,2]$</td><td>$[-1,-3]$</td></tr>
      <tr><td>with ReLU</td><td>$W_1\mathbf{x}=[-3,2]\to[0,2]$, then $W_2[0,2]$</td><td>$[2,0]$</td></tr></table>
      <p>Different answers: the bend lets the network carve out curved, conditional behaviour that no single matrix can. This "matrix → bend → matrix → bend" pattern is the whole of a basic neural network.</p>
      ~~~python
W1 = np.array([[1, -2], [0, 1]]);  W2 = np.array([[1, 1], [1, 0]])
x = np.array([1, 2])
h = W1 @ x                      # [-3, 2]
print(W2 @ h)                   # without ReLU
print(W2 @ np.maximum(h, 0))    # with ReLU
~~~
      ~~~out
[-1 -3]
[2 0]
~~~`},
   ],
   terms:[
    ['Matrix','Grid of numbers; as a function, it transforms vectors.'],
    ['Weights','Matrix entries a network learns.'],
    ['Shape','(rows × columns). Inner dimensions must match to multiply.'],
    ['Determinant','Area-scaling factor; 0 means space is flattened.'],
    ['Eigenvector / eigenvalue','Direction only stretched by the matrix / its stretch factor.'],
    ['Rank','Number of independent directions a matrix really uses.'],
    ['SVD','$A=U\\Sigma V^\\top$: rotate, stretch, rotate.']],
   takeaways:[
    'Matrix × vector = a row-by-row set of dot products, and also a weighted mix of columns.',
    'A neural-network layer is $W\\mathbf{x}+\\mathbf{b}$; GPUs do whole batches as one matrix multiplication.',
    'Check shapes first: $(m\\times n)(n\\times p)=(m\\times p)$.',
    'det = 0 ⇒ information destroyed; eigenvectors = untouched directions; SVD/low rank = compression (LoRA).'],
   links:[['3Blue1Brown — Linear transformations','https://www.3blue1brown.com/lessons/linear-transformations'],['3Blue1Brown — Determinant','https://www.3blue1brown.com/lessons/determinant'],['3Blue1Brown — Eigenvectors and eigenvalues','https://www.3blue1brown.com/lessons/eigenvalues'],['LoRA paper','https://arxiv.org/abs/2106.09685']],
   check:[
    ['Compute $\\begin{bmatrix}2&0\\\\1&3\\end{bmatrix}\\begin{bmatrix}4\\\\1\\end{bmatrix}$.', R`<p>Row 1: $2\cdot4+0\cdot1=8$. Row 2: $1\cdot4+3\cdot1=7$. Result: $\begin{bmatrix}8\\7\end{bmatrix}$.</p><p>Column view check: $4\begin{bmatrix}2\\1\end{bmatrix}+1\begin{bmatrix}0\\3\end{bmatrix}=\begin{bmatrix}8\\4\end{bmatrix}+\begin{bmatrix}0\\3\end{bmatrix}=\begin{bmatrix}8\\7\end{bmatrix}$ ✓.</p>`],
    ['Can you multiply a $(5\\times3)$ matrix by a $(4\\times2)$ matrix? If not, what would fix it?', R`<p>No — the inner dimensions (3 and 4) differ. Reversing the order fails too: $(4\times2)(5\times3)$ needs $2=5$. To multiply, the second matrix needs 3 rows, e.g. $(3\times2)$, giving a $(5\times2)$ result.</p>`],
    ['A $2\\times2$ matrix has determinant 0. What does it do to a square, and can it be undone?', R`<p>It flattens the square into a line segment (zero area). Many input points map to the same output, so you can't tell which one you started from: <b>not invertible</b>, information is lost.</p>`],
    ['Verify that $(1,1)$ is an eigenvector of $\\begin{bmatrix}2&1\\\\1&2\\end{bmatrix}$ and give the eigenvalue.', R`<p>$A(1,1)=(2\cdot1+1\cdot1,\ 1\cdot1+2\cdot1)=(3,3)=3\cdot(1,1)$. Same direction, scaled by 3 → eigenvalue $\lambda=3$.</p>`],
    ['LoRA with rank 16 on a $2048\\times2048$ weight matrix. How many trainable numbers vs. the full matrix?', R`<p>Full: $2048\cdot2048=4{,}194{,}304$. LoRA: $B$ is $2048\times16$ and $A$ is $16\times2048$ → $2\cdot2048\cdot16=65{,}536$. Ratio $=65{,}536/4{,}194{,}304=1/64\approx1.6\%$.</p>`]]},

  /* ------------------------------------------------------------------ 3 */
  {id:'calculus', title:'Derivatives & gradients', status:'partial',
   hook:'Learning means nudging millions of numbers to reduce an error. Derivatives tell us which way (and how hard) to nudge each one.',
   blocks:[
    {h:'Derivative = rate of change = slope', html:R`
      <p>If $f(x)$ is a car's position at time $x$, then the derivative $f'(x)$ is its <b>speed</b>: how fast $f$ changes as $x$ changes. Graphically it is the <b>slope of the tangent line</b> at that point.</p>
      $$f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}$$
      <p>In words: nudge $x$ by a tiny $h$, see how much $f$ moved, divide. <b>Worked:</b> $f(x)=x^2$ at $x=3$ with $h=0.001$: $\frac{3.001^2-3^2}{0.001}=\frac{9.006001-9}{0.001}=6.001\approx\mathbf{6}$, which matches the rule $\frac{d}{dx}x^2=2x=6$.</p>
      <table><tr><th>function</th><th>derivative</th></tr>
      <tr><td>constant $c$</td><td>$0$</td></tr><tr><td>$x^n$</td><td>$n\,x^{n-1}$</td></tr>
      <tr><td>$e^x$</td><td>$e^x$</td></tr><tr><td>$\ln x$</td><td>$1/x$</td></tr>
      <tr><td>$\sin x$</td><td>$\cos x$</td></tr>
      <tr><td>$f+g$</td><td>$f'+g'$</td></tr></table>
      <p>What the number tells you: <b>positive</b> slope → $f$ rises as $x$ grows; <b>negative</b> → falls; <b>zero</b> → flat (a bottom, top, or saddle). The lab below lets you feel this.</p>`},
    {lab:'der'},
    {h:'The chain rule', html:R`
      <p>When functions are nested — $f$ applied to the output of $g$ — rates of change <b>multiply</b> (like gears: if gear 1 turns gear 2 at 3:1 and gear 2 turns gear 3 at 2:1, gear 1 turns gear 3 at 6:1).</p>
      $$\frac{d}{dx}f\big(g(x)\big)=f'\big(g(x)\big)\cdot g'(x)$$
      <p><b>Worked:</b> $\frac{d}{dx}\sin(x^2)$. Outer $f=\sin$, inner $g=x^2$. $f'(g)=\cos(x^2)$, $g'=2x$. Answer: $\cos(x^2)\cdot2x$.</p>
      <div class="callout"><b>In LLMs:</b> a neural network is a long chain of nested functions (layer after layer after loss). <b>Backpropagation</b> is just the chain rule applied systematically from the loss back to every weight.</div>`},
    {kind:'example', h:'One neuron’s loss and its derivative', html:R`
      <p>Model: predict $\hat y = w\,x$. One data point: $x=3$, true $y=10$. Loss: squared error $L=(wx-y)^2$. Start with $w=2$.</p>
      <p>Forward: prediction $=6$, error $u=wx-y=-4$, loss $L=u^2=16$.</p>
      <p>Chain rule with $u=wx-y$: $\dfrac{dL}{dw}=\dfrac{dL}{du}\cdot\dfrac{du}{dw}=2u\cdot x=2(-4)(3)=\mathbf{-24}$.</p>
      <p><b>Reading the answer:</b> the slope is negative, so <i>increasing</i> $w$ <i>decreases</i> the loss. Gradient descent will do $w\leftarrow w-\eta\cdot(-24)$, i.e. move $w$ up. Sensible: the prediction (6) was too low, we need a bigger $w$.</p>
      ~~~python
f = lambda w: (w * 3 - 10) ** 2
h = 1e-5
print((f(2 + h) - f(2 - h)) / (2 * h))   # numerical slope check
~~~
      ~~~out
-24.00000000042368
~~~`},
    {h:'Partial derivatives and the gradient', html:R`
      <p>Real models have millions of inputs (weights), not one. A <b>partial derivative</b> $\frac{\partial f}{\partial x}$ is the slope with respect to <i>one</i> variable while holding all the others fixed. Collect them all into a vector — the <b>gradient</b>:</p>
      $$\nabla f=\left[\frac{\partial f}{\partial x_1},\ \frac{\partial f}{\partial x_2},\ \dots,\ \frac{\partial f}{\partial x_n}\right]$$
      <div class="analogy"><b>Picture it:</b> you stand on a foggy hillside and can only feel the ground at your feet. $\nabla f$ points in the direction of <b>steepest uphill</b>, and its length says how steep. To <i>reduce</i> a loss, walk the opposite way: $-\nabla f$.</div>
      <p><b>Worked:</b> $f(x,y)=x^2+3y^2$. Treat $y$ as constant to get $\frac{\partial f}{\partial x}=2x$; treat $x$ as constant to get $\frac{\partial f}{\partial y}=6y$. At the point $(1,1)$: $\nabla f=(2,6)$ — uphill is mostly in the $y$ direction because the bowl is steeper there. Descent direction: $(-2,-6)$. Click on the bowl below to see this.</p>`},
    {lab:'grad'},
    {h:'Backpropagation on a tiny graph', html:R`
      <p>Break a computation into small steps, record each step's local derivative, then <b>multiply local derivatives along the path</b> from the loss back to each weight. Take $L=(wx+b-y)^2$ with $x=3,\ y=10,\ w=2,\ b=1$:</p>
      <table><tr><th>step</th><th>forward value</th><th>local derivative</th></tr>
      <tr><td>$z=w\cdot x$</td><td>$6$</td><td>$\partial z/\partial w=x=3$</td></tr>
      <tr><td>$a=z+b$</td><td>$7$</td><td>$\partial a/\partial z=1,\ \partial a/\partial b=1$</td></tr>
      <tr><td>$e=a-y$</td><td>$-3$</td><td>$\partial e/\partial a=1$</td></tr>
      <tr><td>$L=e^2$</td><td>$9$</td><td>$\partial L/\partial e=2e=-6$</td></tr></table>
      <p>Backward: $\frac{\partial L}{\partial w}=(-6)\cdot1\cdot1\cdot3=\mathbf{-18}$ and $\frac{\partial L}{\partial b}=(-6)\cdot1\cdot1=\mathbf{-6}$.</p>
      ~~~python
x, y = 3.0, 10.0
w, b = 2.0, 1.0

# forward pass
z = w * x
a = z + b
e = a - y
L = e ** 2

# backward pass (chain rule, from the loss backwards)
dL_de = 2 * e            # -6
dL_da = dL_de * 1        # -6
dL_dw = dL_da * x        # -18
dL_db = dL_da * 1        # -6
print(L, dL_dw, dL_db)
~~~
      ~~~out
9.0 -18.0 -6.0
~~~
      <p>Libraries do this for you automatically ("autograd"): in PyTorch you write the forward pass, call <code>loss.backward()</code>, and read <code>w.grad</code>. A <b>Jacobian</b> is the generalisation to functions with several outputs: a matrix of all slopes, e.g. $f(x,y)=(x+y,\,xy)$ has $J=\begin{bmatrix}1&1\\y&x\end{bmatrix}$.</p>`}
    ,{lab:'backprop'},
    {h:'Going deeper: why backprop, not just trying nudges?', html:R`
      <p>You could estimate each weight's slope numerically: nudge the weight by a tiny $h$, rerun the model, see how the loss moved (the $(f(x+h)-f(x-h))/2h$ trick). That costs <b>two full forward passes per weight</b>. For a model with one billion weights that is two billion forward passes <i>for a single training step</i>.</p>
      <p>Backpropagation reuses the intermediate values from one forward pass and walks the graph backwards once, producing the slope for <b>every</b> weight in roughly the cost of two forward passes. That difference — a billion-fold — is why deep learning is feasible at all. The numerical check is still useful as a <i>test</i> of your gradients on a tiny model (it's what you'll do in the project).</p>
      <div class="callout"><b>Debugging habit:</b> if your hand-derived gradient and the numerical slope disagree by more than a tiny amount, one of them is wrong — almost always the hand-derived one.</div>`},
   ],
   terms:[
    ['Derivative','Instantaneous rate of change; slope of the tangent.'],
    ['Partial derivative','Slope w.r.t. one variable, others held fixed.'],
    ['Gradient $\\nabla f$','Vector of all partial derivatives; points steepest uphill.'],
    ['Chain rule','Rates of change multiply through nested functions.'],
    ['Backpropagation','Chain rule applied from loss back to every weight.'],
    ['Jacobian','Matrix of partial derivatives for multi-output functions.']],
   takeaways:[
    'The gradient says how each parameter affects the loss; step opposite to it to improve.',
    'Chain rule ⇒ backprop: multiply local derivatives along the path.',
    'You can always sanity-check a derivative numerically with $(f(x+h)-f(x-h))/2h$.'],
   links:[['3Blue1Brown — Derivatives','https://www.3blue1brown.com/lessons/derivatives'],['3Blue1Brown — Chain rule','https://www.3blue1brown.com/lessons/chain-rule-and-product-rule'],['3Blue1Brown — Backpropagation calculus','https://www.3blue1brown.com/lessons/backpropagation-calculus'],['Karpathy — micrograd (backprop in ~100 lines)','https://github.com/karpathy/micrograd']],
   check:[
    ['Differentiate $\\sin(x^2)$ and evaluate the derivative at $x=0$.', R`<p>Chain rule: $\cos(x^2)\cdot2x$. At $x=0$: $\cos(0)\cdot0=\mathbf0$ — the curve is flat there.</p>`],
    ['For $f(x,y)=x^2+3y^2$, find $\\nabla f$ at $(2,-1)$. Which way do you step to reduce $f$?', R`<p>$\nabla f=(2x,\,6y)=(4,\,-6)$. Step along $-\nabla f=(-4,\,+6)$: decrease $x$, increase $y$ (both move toward 0, the minimum).</p>`],
    ['In the neuron example ($L=(wx-y)^2$, $x=3$, $y=10$), what is $dL/dw$ at $w=5$, and which way should $w$ move?', R`<p>$u=wx-y=15-10=5$; $dL/dw=2u\cdot x=2\cdot5\cdot3=\mathbf{30}$. Positive slope ⇒ decreasing $w$ reduces loss, so $w$ moves <b>down</b> (towards $10/3\approx3.33$ where the loss is 0).</p>`],
    ['Why must we step <i>against</i> the gradient?', R`<p>The gradient points in the direction the loss increases fastest. We want the loss to decrease, so we go the opposite way: $w\leftarrow w-\eta\nabla L$.</p>`]]},

  /* ------------------------------------------------------------------ 4 */
  {id:'probability', title:'Probability, Bayes & softmax', status:'new',
   hook:'An LLM never outputs "the answer". It outputs a probability for every possible next token, and then we pick from it.',
   blocks:[
    {h:'Probability basics', html:R`
      <p>A <b>probability</b> is a number from 0 (impossible) to 1 (certain) measuring how likely an outcome is. The probabilities of all possible, mutually exclusive outcomes add to <b>1</b>.</p>
      <ul><li>Fair die: $P(\text{rolling }4)=1/6$. $P(\text{not 4})=1-1/6=5/6$.</li>
      <li><b>Independent</b> events multiply: $P(\text{two heads})=0.5\times0.5=0.25$.</li>
      <li><b>Conditional</b> probability $P(A\mid B)$ = chance of $A$ <i>given that</i> $B$ happened. Example: first die shows 3; $P(\text{sum}=7\mid\text{first}=3)=P(\text{second}=4)=1/6$.</li></ul>
      <p>The key rule connecting them: $P(A,B)=P(A)\cdot P(B\mid A)$ (chance of both = chance of $A$ times chance of $B$ once $A$ happened).</p>
      <div class="callout"><b>This is literally how LLMs model text.</b> Applying the rule repeatedly: $$P(w_1,w_2,\dots,w_n)=P(w_1)\,P(w_2\mid w_1)\,P(w_3\mid w_1,w_2)\cdots$$ An LLM learns each factor: "given the words so far, how likely is each next word?". E.g. $P(\text{the cat sat})=P(\text{the})\cdot P(\text{cat}\mid\text{the})\cdot P(\text{sat}\mid\text{the cat})=0.05\cdot0.01\cdot0.2=10^{-4}$.</div>`},
    {h:'Bayes’ theorem: updating beliefs', html:R`
      <p>Bayes tells you how to flip a conditional probability — from "how likely is this evidence if the hypothesis is true" to "how likely is the hypothesis given the evidence":</p>
      $$P(H\mid E)=\frac{P(E\mid H)\,P(H)}{P(E)}$$
      <p>$P(H)$ is the <b>prior</b> (what you believed before), $P(E\mid H)$ the <b>likelihood</b>, $P(H\mid E)$ the <b>posterior</b> (updated belief).</p>`},
    {kind:'example', h:'The medical-test trap (use counts, not formulas)', html:R`
      <p>A disease affects 1% of people. The test detects 90% of sick people (<b>sensitivity</b>) but also wrongly flags 9% of healthy people (<b>false-positive rate</b>). You test positive. How likely are you sick?</p>
      <p>Imagine 1000 people:</p>
      <ul><li>10 are sick → 9 test positive (90%).</li><li>990 are healthy → $0.09\times990\approx89$ test positive.</li></ul>
      <p>Total positives ≈ $9+89=98$; only 9 are truly sick. So $P(\text{sick}\mid\text{positive})\approx9/98\approx\mathbf{9\%}$, <i>not</i> 90%. The huge healthy group generates far more false alarms than the small sick group generates true hits. <b>Priors matter.</b></p>`},
    {lab:'bayes'},
    {h:'Distributions: categorical and Gaussian', html:R`
      <p>A <b>probability distribution</b> assigns a probability to each possible outcome.</p>
      <ul><li><b>Categorical</b>: choose one of $K$ options with probabilities $p_1,\dots,p_K$ summing to 1. A language model's output is a categorical distribution over the vocabulary (e.g. $K=50{,}000$).</li>
      <li><b>Gaussian (normal)</b>: the bell curve, defined by a mean $\mu$ and spread $\sigma$ (about 68% of values within $\pm\sigma$, 95% within $\pm2\sigma$). Used to randomly initialise weights (small $\sigma$, e.g. 0.02) and to model noise.</li></ul>`},
    {h:'Expectation and variance', html:R`
      <p><b>Expectation</b> (mean): the probability-weighted average, $\mathbb{E}[X]=\sum_x x\,P(x)$. <b>Variance</b>: the average squared distance from the mean, $\operatorname{Var}(X)=\mathbb{E}\big[(X-\mu)^2\big]$; its square root is the standard deviation.</p>
      <p><b>Worked (fair die):</b> $\mathbb{E}[X]=\frac{1+2+\dots+6}{6}=3.5$. $\operatorname{Var}(X)=\frac{(1-3.5)^2+\dots+(6-3.5)^2}{6}=\frac{17.5}{6}=\frac{35}{12}\approx2.92$.</p>
      <div class="callout"><b>In ML:</b> the training loss is an <i>expectation</i> over all possible text. We can't compute it exactly, so we estimate it by averaging over a small random batch. The batch estimate is noisy — that noise is variance, and it's why bigger batches give steadier training.</div>`},
    {h:'Softmax: turning scores into probabilities', html:R`
      <p>The network's last layer produces a raw score for each token, called a <b>logit</b> — any real number, possibly negative, not summing to anything in particular. <b>Softmax</b> converts logits into a valid distribution: exponentiate (makes everything positive and exaggerates differences), then divide by the total (makes them sum to 1).</p>
      $$p_i=\frac{e^{z_i}}{\sum_{j}e^{z_j}}$$
      <p><b>Worked:</b> logits $z=[2.0,\,1.0,\,0.1]$ → $e^z=[7.389,\,2.718,\,1.105]$, sum $=11.212$ → $p=[0.659,\,0.242,\,0.099]$.</p>
      <p><b>Temperature</b> $T$ divides the logits first ($z/T$). Low $T$ sharpens the distribution; high $T$ flattens it:</p>
      <table><tr><th>T</th><th>probabilities for [2.0, 1.0, 0.1]</th><th>behaviour</th></tr>
      <tr><td>0.5</td><td>[0.864, 0.117, 0.019]</td><td>confident, predictable</td></tr>
      <tr><td>1</td><td>[0.659, 0.242, 0.099]</td><td>as trained</td></tr>
      <tr><td>2</td><td>[0.502, 0.304, 0.194]</td><td>flatter, more random</td></tr></table>
      ~~~python
def softmax(z, T=1.0):
    z = np.array(z) / T
    z = z - z.max()          # numerical trick: avoids overflow in exp(); result is unchanged
    e = np.exp(z)
    return e / e.sum()

print(softmax([2.0, 1.0, 0.1]).round(3))
print(softmax([2.0, 1.0, 0.1], T=0.5).round(3))
~~~
      ~~~out
[0.659 0.242 0.099]
[0.864 0.117 0.019]
~~~`},
    {lab:'soft'},
    {h:'Choosing the next token (sampling)', html:R`
      <p>Given the distribution, the model must pick one token. Common strategies:</p>
      ~~~pseudo
probs = softmax(logits / temperature)

greedy:  pick the token with the highest probability        # deterministic
sample:  pick randomly, weighted by probs                    # varied output
top-k:   keep only the k most likely tokens, renormalise, then sample
top-p:   keep the smallest set of tokens whose probs add up to p, renormalise, then sample
~~~
      ~~~python
rng = np.random.default_rng(0)
vocab = ["mat", "sofa", "roof", "moon"]
probs = [0.55, 0.25, 0.15, 0.05]
token = rng.choice(vocab, p=probs)   # weighted random pick
~~~
      <p>These knobs (<code>temperature</code>, <code>top_p</code>, <code>top_k</code>) are exactly the settings you will see in LLM APIs.</p>`},
    {kind:'example', h:'Going deeper: top-k and top-p, with numbers', html:R`
      <p>Why not always take the most likely token (greedy)? It gets repetitive and dull; and always sampling from the full distribution occasionally picks very unlikely junk. Truncating the tail is the compromise. Probabilities for five candidate tokens: $[0.50,\,0.30,\,0.10,\,0.06,\,0.04]$.</p>
      <ul><li><b>Top-k = 2</b>: keep the two best, $[0.5,0.3]$, and renormalise by their sum 0.8 → $[0.625,\,0.375]$.</li>
      <li><b>Top-p = 0.9</b>: keep the smallest group whose probabilities sum to at least 0.9: $0.5+0.3+0.1=0.9$ → three tokens; renormalise by 0.9 → $[0.556,\,0.333,\,0.111]$.</li></ul>
      <p>Top-p adapts: when the model is confident (one token has 0.95) it keeps only that token; when unsure it keeps many. Top-k always keeps exactly $k$.</p>
      ~~~python
p = np.array([0.50, 0.30, 0.10, 0.06, 0.04])
topk = p[:2] / p[:2].sum()
topp = p[:3] / p[:3].sum()
print(topk.round(3), topp.round(3))
~~~
      ~~~out
[0.625 0.375] [0.556 0.333 0.111]
~~~`},
   ],
   terms:[
    ['Probability','Number in [0,1]; all outcomes sum to 1.'],
    ['Conditional $P(A\\mid B)$','Chance of A given B happened.'],
    ['Prior / posterior','Belief before / after seeing evidence.'],
    ['Categorical distribution','One-of-K choice with a probability per option.'],
    ['Logit','Raw (unnormalised) model score.'],
    ['Softmax','Logits → probabilities that sum to 1.'],
    ['Temperature','Divides logits: low = sharp, high = flat.'],
    ['Expectation / variance','Weighted mean / average squared spread.']],
   takeaways:[
    'LLMs model $P(\\text{next token}\\mid\\text{previous tokens})$ and chain these to get probabilities of whole texts.',
    'Bayes: always consider how common the thing was to begin with (the prior).',
    'Softmax turns arbitrary scores into a distribution; temperature controls randomness.',
    'Sampling strategies (greedy, top-k, top-p) all act on that distribution.'],
   links:[['3Blue1Brown — Bayes theorem','https://www.3blue1brown.com/lessons/bayes-theorem'],['Seeing Theory (interactive probability)','https://seeing-theory.brown.edu/'],['Wikipedia — Softmax function','https://en.wikipedia.org/wiki/Softmax_function']],
   check:[
    ['Two independent events have probabilities 0.3 and 0.5. What is the chance both happen?', R`<p>Independent ⇒ multiply: $0.3\times0.5=\mathbf{0.15}$.</p>`],
    ['Disease prevalence 2%, sensitivity 95%, false-positive rate 5%. Estimate $P(\\text{sick}\\mid\\text{positive})$ using 1000 people.', R`<p>Sick: 20 → $0.95\cdot20=19$ positive. Healthy: 980 → $0.05\cdot980=49$ positive. Positives: $19+49=68$. $P=19/68\approx\mathbf{28\%}$. Better than the 9% example because the disease is more common (higher prior).</p>`],
    ['Compute softmax of logits $[0,\\,0]$. Then of $[0,\\,\\ln 3]$.', R`<p>$[0,0]$: $e^0=1$ each → $[0.5,\,0.5]$. $[0,\ln3]$: $e^0=1$, $e^{\ln3}=3$; sum 4 → $[0.25,\,0.75]$. Notice a logit gap of $\ln3$ gives odds of 3:1.</p>`],
    ['What happens to the distribution as temperature $\\to0$? As $T\\to\\infty$?', R`<p>$T\to0$: the largest logit dominates, probability → 1 for the top token (greedy, deterministic). $T\to\infty$: logits all shrink toward 0, so the distribution becomes uniform (pure randomness).</p>`],
    ['Expected value of a fair die roll that pays 1 for even faces and 0 for odd faces?', R`<p>$\mathbb E=1\cdot P(\text{even})+0\cdot P(\text{odd})=1\cdot\frac12=\mathbf{0.5}$.</p>`]]},

  /* ------------------------------------------------------------------ 5 */
  {id:'information', title:'Entropy, cross-entropy & KL', status:'new',
   hook:'This is the exact number an LLM is trained to minimise. We build it up from one idea: surprise.',
   blocks:[
    {h:'Surprise and entropy', html:R`
      <p>How surprised are you by an event of probability $p$? Rare ⇒ very surprising, certain ⇒ not at all. The standard measure is $-\log_2 p$ in <b>bits</b>:</p>
      <table><tr><th>$p$</th><th>surprise $-\log_2p$</th></tr><tr><td>1</td><td>0 bits</td></tr><tr><td>1/2</td><td>1 bit</td></tr><tr><td>1/8</td><td>3 bits</td></tr><tr><td>1/1024</td><td>10 bits</td></tr></table>
      <p><b>Entropy</b> is the <i>average</i> surprise of a distribution: how unpredictable it is.</p>
      $$H(p)=-\sum_i p_i\log_2 p_i$$
      <ul><li>Fair coin $[0.5,0.5]$: $H=1$ bit (maximum uncertainty for two outcomes).</li>
      <li>Biased coin $[0.9,0.1]$: $H=-(0.9\log_2 0.9+0.1\log_2 0.1)\approx0.469$ bits (mostly predictable).</li>
      <li>Fair die: $\log_2 6\approx2.585$ bits.</li>
      <li>Always-heads coin: $0$ bits.</li></ul>
      <p class="hint">Bits use $\log_2$; ML code usually uses the natural log $\ln$ (units: "nats"). Only a constant factor differs ($1\text{ nat}\approx1.443$ bits).</p>`},
    {h:'Cross-entropy: the LLM training loss', html:R`
      <p>Now suppose <b>reality</b> is distribution $p$, but your <b>model</b> believes distribution $q$. <b>Cross-entropy</b> is your average surprise when you judge real events using the model's probabilities:</p>
      $$H(p,q)=-\sum_i p_i\log q_i$$
      <p>It is always at least $H(p)$, and equals it only when $q=p$.</p>
      <p><b>For next-token prediction</b> reality is "this one token is correct": $p$ is one-hot (1 for the right token, 0 elsewhere). The sum collapses to a single term:</p>
      $$\text{loss}=-\ln q(\text{correct token})$$
      <p>Averaged over all tokens in the training text, this is the number being minimised. It is also the <b>negative log-likelihood</b>: minimising it is the same as maximising the probability the model assigns to the real data (<b>maximum likelihood</b>).</p>`},
    {lab:'nll'},
    {kind:'example', h:'Computing the loss by hand', html:R`
      <p>Correct token is the first one. The model's distribution is $q=[0.6,\,0.3,\,0.1]$.</p>
      <p>$H(p,q)=-\log_2 0.6\approx\mathbf{0.737}$ bits. If it had said $q=[0.1,0.3,0.6]$ the loss would be $-\log_2 0.1\approx3.32$ bits. If it were perfectly sure and right: $-\log_2 1=0$.</p>
      <p><b>Why logs?</b> Probability of a whole text is a <i>product</i> of per-token probabilities, which shrinks absurdly fast: $0.01^{100}=10^{-200}$ and $0.01^{1000}$ underflows to exactly 0 in a computer. Taking logs turns the product into a <i>sum</i>, which is numerically safe and has friendly gradients.</p>
      ~~~python
def entropy(p):
    p = np.array(p);  return -(p * np.log2(p)).sum()

def cross_entropy(p, q):
    return -(np.array(p) * np.log2(q)).sum()

print(entropy([0.5, 0.5]))
print(entropy([0.9, 0.1]))
print(cross_entropy([1, 0, 0], [0.6, 0.3, 0.1]))
~~~
      ~~~out
1.0
0.4689955935892812
0.7369655941662062
~~~
      <p><b>A useful sanity check:</b> a brand-new, untrained model is roughly uniform, so its loss is about $\ln V$ for vocabulary size $V$. For $V=50{,}000$: $\ln 50000\approx10.8$. If your training starts near that and falls, things are working.</p>`},
    {h:'KL divergence and perplexity', html:R`
      <p><b>KL divergence</b> measures how much worse model $q$ is than the truth $p$ — the <i>extra</i> bits you pay for being wrong:</p>
      $$D_{\mathrm{KL}}(p\,\Vert\,q)=H(p,q)-H(p)=\sum_i p_i\log\frac{p_i}{q_i}$$
      <p>It is $\ge0$, equals 0 only when $q=p$, and is <b>not symmetric</b> ($D_{KL}(p\Vert q)\ne D_{KL}(q\Vert p)$). <b>Worked:</b> $p=[0.5,0.5]$, $q=[0.9,0.1]$: $H(p,q)=0.5(0.152)+0.5(3.322)=1.737$; $H(p)=1$; so KL $=0.737$ bits. Since $H(p)$ is fixed by the data, minimising cross-entropy and minimising KL are the same job. KL is also used in RLHF to stop a fine-tuned model drifting too far from its original.</p>
      <p><b>Perplexity</b> turns the loss into an intuitive number: $\text{PPL}=2^{H(p,q)}$ (or $e^{\text{loss in nats}}$). It means "the model is as uncertain as if choosing uniformly among PPL equally likely tokens". Lower is better.</p>
      <p><b>Worked:</b> a model assigns the correct tokens in a 3-token text probabilities $0.5,\,0.25,\,0.125$. Surprises: 1, 2, 3 bits; mean $=2$ bits; perplexity $=2^2=\mathbf4$.</p>`},
    {lab:'ent'},
    {h:'Going deeper: reading loss numbers, and why not accuracy?', html:R`
      <p><b>Loss ↔ perplexity cheat sheet</b> (natural log, so PPL $=e^{\text{loss}}$):</p>
      <table><tr><th>average loss (nats)</th><th>perplexity</th><th>reads as</th></tr>
      <tr><td>1.0</td><td>2.72</td><td>choosing between ~3 tokens</td></tr><tr><td>2.0</td><td>7.39</td><td>~7 tokens</td></tr><tr><td>3.0</td><td>20.1</td><td>~20 tokens</td></tr></table>
      <p><b>Why train on cross-entropy instead of "accuracy" (was the top guess right?)</b> Accuracy only changes when the top choice flips, so most small improvements are invisible to it, and it has no useful slope to follow. Cross-entropy responds to every bit of progress. Two models that are both wrong on a token: one gave the right answer probability 0.4, the other 0.01. Accuracy scores both 0. Cross-entropy gives $-\ln0.4=0.916$ vs $-\ln0.01=4.605$, rewarding the better one fivefold and giving gradient descent a direction to follow.</p>`},
   ],
   terms:[
    ['Surprise','$-\\log p$: rarer ⇒ more surprising.'],
    ['Entropy $H(p)$','Average surprise: unpredictability of a distribution.'],
    ['Cross-entropy $H(p,q)$','Average surprise using model $q$ on reality $p$ — the LLM loss.'],
    ['Negative log-likelihood','$-\\log$ of probability the model gave the data; same as cross-entropy here.'],
    ['KL divergence','Extra cost of using $q$ instead of $p$; $\\ge 0$.'],
    ['Perplexity','$2^{H}$ (or $e^{\\text{loss}}$): effective number of equally likely choices.']],
   takeaways:[
    'LLM training loss = $-\\ln$ (probability assigned to the true next token), averaged over text.',
    'Minimising it = maximum likelihood = making real text more probable under the model.',
    'Logs turn products into sums (numerical stability); perplexity is just the loss made intuitive.'],
   links:[['Chris Olah — Visual Information Theory','https://colah.github.io/posts/2015-09-Visual-Information/'],['Wikipedia — Kullback–Leibler divergence','https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence'],['Wikipedia — Perplexity','https://en.wikipedia.org/wiki/Perplexity']],
   check:[
    ['Entropy of a coin with $P(\\text{heads})=0.5$? With $P=1$?', R`<p>Fair: $-(0.5\log_20.5+0.5\log_20.5)=1$ bit. Always heads: $-(1\cdot\log_21+0)=0$ bits (no uncertainty at all).</p>`],
    ['The correct token gets probability 0.125. What is the loss in bits, and what would the perplexity be if that happened on every token?', R`<p>Loss $=-\log_2 0.125=3$ bits. Perplexity $=2^3=\mathbf8$: as uncertain as picking among 8 equally likely tokens.</p>`],
    ['An untrained model has a 32,000-token vocabulary and outputs a uniform distribution. What loss (in nats) do you expect at step 0?', R`<p>Every token has probability $1/32000$, so loss $=-\ln(1/32000)=\ln32000\approx\mathbf{10.37}$.</p>`],
    ['Why is minimising cross-entropy the same as maximum likelihood?', R`<p>Likelihood of the data = product of the probabilities the model gave the true tokens. Maximising a product is the same as maximising its log (a sum), which is the same as minimising the negative log — i.e. the average cross-entropy loss.</p>`]]},

  /* ------------------------------------------------------------------ 6 */
  {id:'optimisation', title:'Gradient descent & optimisers', status:'new',
   hook:'The loop that turns random numbers into a language model: use the gradient to take a small step downhill, again and again.',
   blocks:[
    {h:'Gradient descent', html:R`
      <div class="analogy"><b>Picture it:</b> a ball rolling downhill in thick fog. It can't see the valley, only feel the local slope — so it keeps stepping in the steepest downhill direction.</div>
      <p>Define a <b>loss function</b> $L(w)$ that scores the parameters $w$ (lower = better). Then repeat:</p>
      $$w\leftarrow w-\eta\,\nabla L(w)$$
      <p>$\eta$ ("eta") is the <b>learning rate</b>, the step size. The arrow $\leftarrow$ means "replace $w$ with the value on the right".</p>`},
    {kind:'example', h:'Gradient descent by hand', html:R`
      <p>Minimise $L(w)=(w-3)^2$ (minimum at $w=3$). Gradient: $L'(w)=2(w-3)$. Start at $w=0$, learning rate $\eta=0.1$.</p>
      <table><tr><th>step</th><th>$w$</th><th>gradient $2(w-3)$</th><th>new $w=w-0.1\cdot g$</th></tr>
      <tr><td>0</td><td>0</td><td>−6</td><td>0.6</td></tr>
      <tr><td>1</td><td>0.6</td><td>−4.8</td><td>1.08</td></tr>
      <tr><td>2</td><td>1.08</td><td>−3.84</td><td>1.464</td></tr>
      <tr><td>3</td><td>1.464</td><td>−3.072</td><td>1.771</td></tr></table>
      <p>It closes in on 3, with smaller steps as the slope flattens. In general each step multiplies the error by $(1-2\eta)$: with $\eta=0.1$ the error shrinks by 0.8× per step ✓. With $\eta=1.1$ that factor is $-1.2$: the error grows and flips sign each step — <b>divergence</b>. That is why a learning rate that is too high blows up training.</p>`},
    {h:'Learning rate and SGD', html:R`
      <ul><li><b>Too small</b>: it crawls and may never get there in practice.</li><li><b>Too large</b>: it overshoots, bounces, or explodes.</li><li>Real LLM runs use a <b>schedule</b>: ramp up briefly (<i>warm-up</i>), then slowly decay.</li></ul>
      <p>The true gradient needs the whole dataset (trillions of tokens). <b>Stochastic gradient descent (SGD)</b> instead computes it on a small random <b>mini-batch</b>: a noisy but cheap estimate of the right direction, repeated very many times. (This is the "variance" from the probability section.)</p>
      ~~~pseudo
for step in 1..N:
    batch = random sample of B examples
    g     = gradient of loss on batch
    w     = w - lr * g
~~~`},
    {lab:'fit'},
    {kind:'example', h:'Linear regression from scratch (your project, step 1)', html:R`
      <p>Fit $\hat y=wx+b$ to data. Loss is the <b>mean squared error</b> $L=\frac1N\sum(\hat y_i-y_i)^2$. Its gradients (chain rule, as in section 3): $\frac{\partial L}{\partial w}=\frac2N\sum(\hat y_i-y_i)x_i$ and $\frac{\partial L}{\partial b}=\frac2N\sum(\hat y_i-y_i)$.</p>
      ~~~python
import numpy as np
rng = np.random.default_rng(42)
x = rng.uniform(-1, 1, 100)
y = 3 * x + 2 + rng.normal(0, 0.3, 100)    # true line: w=3, b=2, plus noise

w, b, lr = 0.0, 0.0, 0.1
for step in range(200):
    pred = w * x + b
    err  = pred - y
    loss = (err ** 2).mean()
    grad_w = 2 * (err * x).mean()
    grad_b = 2 * err.mean()
    w -= lr * grad_w
    b -= lr * grad_b
    if step in (0, 9, 49, 199):
        print(step, round(w, 3), round(b, 3), round(loss, 4))
~~~
      ~~~out
0 0.168 0.383 6.4465
9 1.345 1.732 1.0887
49 2.866 1.991 0.0934
199 3.011 1.996 0.0863
~~~
      <p>The loss falls and $(w,b)$ lands near $(3,2)$. The leftover loss ≈ 0.09 is the noise variance ($0.3^2$) which no line can remove. <b>Logistic regression</b> is the same loop for yes/no answers: prediction $\hat p=\sigma(wx+b)$ with $\sigma(t)=1/(1+e^{-t})$ squashing any score into $(0,1)$; the loss is the cross-entropy from section 5, and the gradient works out to a strikingly similar $\frac1N\sum(\hat p_i-y_i)x_i$.</p>`},
    {h:'Momentum and Adam', html:R`
      <p>In a long narrow valley, plain gradient descent zig-zags across the steep walls while crawling along the floor (try it below: raise "valley steepness").</p>
      <p><b>Momentum</b> keeps a running velocity — a heavy ball. Consistent directions build speed, back-and-forth wiggles cancel:</p>
      ~~~pseudo
v = beta * v + grad            # beta ~ 0.9: remember 90% of previous velocity
w = w - lr * v
~~~
      <p><b>Adam</b> adds a second trick: track how large each parameter's gradients typically are and scale its step accordingly. Parameters with huge gradients take smaller steps; those with tiny gradients take bigger ones. Almost every LLM is trained with Adam (or its variant <b>AdamW</b>, typical learning rate ~$3\times10^{-4}$ with warm-up and decay).</p>
      ~~~pseudo
m = beta1 * m + (1 - beta1) * grad          # average gradient   (momentum)
v = beta2 * v + (1 - beta2) * grad**2       # average squared gradient (size)
w = w - lr * m / (sqrt(v) + 1e-8)           # per-parameter step size
~~~
      <p><b>Convexity:</b> a convex loss (one bowl) has a single minimum, so descent always finds the best answer. Neural-network losses are not convex — they have many valleys and flat saddle points — yet gradient descent with these tricks still finds very good solutions in practice.</p>`},
    {lab:'gd'},
    {kind:'example', h:'Going deeper: learning-rate warm-up and decay', html:R`
      <p>Early in training the gradients are noisy and the weights random, so a big step can wreck things; late in training you want small steps to settle into a minimum. So big runs use a <b>schedule</b>: ramp the learning rate up from 0 (<i>warm-up</i>), then decay it (often following half a cosine wave):</p>
      ~~~pseudo
warmup = 1000;  total = 10000;  peak = 3e-4;  floor = 3e-5
if step < warmup:
    lr = peak * step / warmup
else:
    progress = (step - warmup) / (total - warmup)
    lr = floor + 0.5 * (peak - floor) * (1 + cos(pi * progress))
~~~
      <p><b>Worked:</b> at step 500 (halfway through warm-up) $\text{lr}=3\times10^{-4}\cdot\frac{500}{1000}=1.5\times10^{-4}$. At step 5500, exactly halfway through the decay, $\text{progress}=0.5$ and $\cos(\pi/2)=0$, so $\text{lr}=3\times10^{-5}+0.5\cdot(2.7\times10^{-4})=1.65\times10^{-4}$. By step 10,000 it has glided down to $3\times10^{-5}$.</p>`},
   ],
   terms:[
    ['Loss function','A number scoring how bad the current parameters are.'],
    ['Learning rate $\\eta$','Step size of each update.'],
    ['SGD / mini-batch','Gradient estimated from a small random sample of data.'],
    ['Momentum','Running average of past gradients to smooth and speed up.'],
    ['Adam / AdamW','Momentum + per-parameter step scaling; the LLM default.'],
    ['Convex','Single-bowl loss with one global minimum.'],
    ['Divergence','Loss exploding, typically from too large a learning rate.']],
   takeaways:[
    'Training = repeat $w\\leftarrow w-\\eta\\nabla L$ on mini-batches.',
    'Learning rate too small = slow; too large = divergence; real runs use warm-up then decay.',
    'Momentum smooths; Adam adapts each parameter’s step — hence its popularity for Transformers.'],
   links:[['3Blue1Brown — Gradient descent','https://www.3blue1brown.com/lessons/gradient-descent'],['Distill — Why Momentum Really Works','https://distill.pub/2017/momentum/'],['Sebastian Ruder — Overview of gradient descent optimizers','https://www.ruder.io/optimizing-gradient-descent/'],['Adam paper','https://arxiv.org/abs/1412.6980']],
   check:[
    ['One step of gradient descent on $L(w)=(w-3)^2$ from $w=5$ with $\\eta=0.25$. Where do you land?', R`<p>$L'(w)=2(w-3)=4$. New $w=5-0.25\cdot4=\mathbf4$. (The error went from 2 to 1: factor $1-2\eta=0.5$ ✓.)</p>`],
    ['With $L(w)=(w-3)^2$ and $\\eta=1.1$, what happens and why?', R`<p>Each step multiplies the error by $1-2\eta=-1.2$. Magnitude > 1, so the error grows each step and flips sign: oscillating divergence. Condition for convergence here: $|1-2\eta|<1$, i.e. $0<\eta<1$.</p>`],
    ['Training loss suddenly becomes NaN/infinity after a few steps. First thing to try?', R`<p>Lower the learning rate (or add warm-up / gradient clipping). Exploding loss is the classic sign of steps that are too large.</p>`],
    ['Why is the loss in the regression example stuck at ≈ 0.09 and not 0?', R`<p>The data contain random noise with standard deviation 0.3, i.e. variance $0.09$. A straight line captures the trend but cannot predict the noise, so the irreducible error stays ≈ $0.09$. A loss near 0 would mean overfitting the noise.</p>`]]}
  ],
  next: R`<p>You now have the vocabulary of the whole field. Build the project to make it stick:</p>
    <p><b>Implement gradient descent for linear <i>and</i> logistic regression in plain NumPy.</b></p>
    <ol><li>Generate $y=3x+2+\text{noise}$ (the code in section 6 is your starting point — retype it, don't paste).</li>
    <li>Write the loss and its gradient by hand; check the gradient against the numerical slope from section 3.</li>
    <li>Plot the loss curve (matplotlib). Try learning rates 0.01, 0.1, 1.0 and explain each curve.</li>
    <li>Repeat for logistic regression on two blobs of 2-D points: sigmoid, cross-entropy loss, decision boundary.</li></ol>
    <p><b>Done when</b> the loss falls, weights land near 3 and 2, and you can explain every line. Then run <code>/learn-topic 2</code> for classical machine learning.</p>`
};
