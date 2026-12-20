# From raw calls to ASR training data

A pipeline that turns unlabelled, multi-speaker, multilingual conversations into
training data for speech recognition.

The sample was 82 audio files, about 5.5 hours. Some were half-hour recordings with
three people talking, some were four-second clips, some were stereo calls, and they
came at three different sample rates. None of it had transcripts. What comes out is
3,222 single-speaker clips with a transcript, a language label, a speaker ID, a
confidence score and a decision: train on it, have a person check it, or drop it.

Then I listened to the output myself, because a pipeline that only reports counts
can't tell you whether its labels are right.

```mermaid
flowchart LR
    A[Raw audio] --> B[Standardize<br/>16 kHz mono]
    B --> C[Cut into clips<br/>VAD + diarization]
    C --> D[Language ID<br/>MMS-LID]
    D --> E[Prisma v3<br/>transcript]
    D --> F1[Whisper]
    D --> F2[MMS-1B-all]
    F1 --> R{Router: best second<br/>opinion per language}
    F2 --> R
    E --> G[Validate]
    R -->|Hindi: Whisper<br/>kn, bn, ta, gu: MMS| G
    G --> H[accepted → train/dev/test]
    G --> I[needs_review → people]
    G --> J[rejected]
    H --> K[listen & audit]
```

## What came out

| | |
|---|---|
| Speech kept | 4.77 h in 3,222 clips, 0.5–15 s each (silence and scraps removed) |
| Languages | Kannada, Gujarati, Tamil, Hindi, Bengali (500–750 clips each) |
| Speakers | 105 |
| Accepted for training | **2,286 clips, 4.24 h** (Kannada 1.64 h, Hindi 0.83, Bengali 0.72, Gujarati 0.64, Tamil 0.41) |
| Sent to people | 680 clips (21%): 563 with a real red flag + 117 random spot-checks |
| Dropped | 373 clips, mostly tiny "haan"/"ok" fragments buried under another speaker |
| Train / dev / test | 1,971 / 177 / 138, split by speaker so no voice is in two splits |
| Second opinion used | Whisper for Hindi; MMS-1B-all for Kannada, Bengali, Tamil, Gujarati |
| Cost | Prisma came to about ₹30 per hour of speech |

### Did it get things right?

I speak Kannada, so I listened to Kannada clips without seeing what the pipeline
had decided, and marked each one correct, minor errors, or wrong.

| | Result |
|---|---|
| Accepted clips that were usable | **43 / 43** (39 correct, 4 minor, 0 wrong) |
| ...including a fresh sample drawn after my last rule change | 9 / 9 when drawn |
| Clips sent to review that actually needed a person | 0 / 12 |
| Good clips wrongly dropped | 1 of 56 |
| Language ID on the first three files, by ear | 3 / 3 (Kannada, Bengali, Kannada) |

So for Kannada, nothing wrong got through. If anything it's still too careful: every
clip it held back was fine, mostly short turns like "ಹಂಪಿಯ." where the language
model wasn't sure. I couldn't audit Gujarati, Tamil or Bengali myself, so
those numbers are unchecked.

## Three things I learned the hard way

**Whisper was confidently wrong.** In my first test it decided a Kannada speaker was
speaking Gujarati, then wrote the Kannada words in Gujarati script. On other clips it
quietly translated the Kannada into fluent English. Its confidence on those was
high. If I had filtered on ASR confidence, all of that would be in the training set
now. So language ID comes from a separate acoustic model (Meta's MMS-LID), and
Whisper is always told which language it's listening to. Over the full run Whisper's
own language guess matched MMS on 0% of Kannada clips.

**A cross-check is only as good as the thing you're checking against.** I first
used Whisper as the independent second opinion on Prisma. How good it is depends a
lot on the language: against Prisma its median character error rate was 0.18 for
Hindi, 0.3–0.5 for Kannada, Tamil and Bengali, and 1.0 for Gujarati, where it mostly
got stuck in loops. My first rule sent every disagreement to a person, which was 48%
of the dataset, and when I listened, every one of those "disagreements" was
Whisper's mistake.

So I added a second candidate, Meta's MMS-1B-all (a speech model with an adapter per
language), and let the pipeline pick the better second opinion for each language:

| Language | Whisper vs Prisma | MMS vs Prisma | Picked | How it was picked |
|---|---|---|---|---|
| Kannada | 0.31 | 0.18 | MMS | against my human-verified clips: MMS 0.25, Whisper 0.46 |
| Bengali | 0.51 | 0.20 | MMS | closeness to Prisma |
| Tamil | 0.47 | 0.36 | MMS | closeness to Prisma |
| Gujarati | 1.00 | 0.39 | MMS | closeness to Prisma |
| Hindi | 0.18 | 0.19 | Whisper | closeness to Prisma |

Kannada is the only language where the choice is backed by transcripts a person
checked. For the rest, "closest to Prisma" is a weaker proxy: it shows which model
resembles Prisma, not which one is right. Gujarati went from having no usable
cross-check at all to a working one.

**Small fixes come from listening.** The speaker in the first file opens with
"ಇವತ್ತೊಂದು ಸಾಮಾನ್ಯವಾದಂತ ಒಂದು ವಿಚಾರ ತಂದಿದೀನಿ". The first transcripts started at
the second word. Speech that begins right at the start of a clip gets clipped by the
model, and adding 0.4 s of silence on either side fixed it:

| | |
|---|---|
| Whisper, no padding | ಸಾಮ್ಮಾನ್ಯ ವದತ್ತ ಒಂದು ವಿಚ್ಚಾರ ತನ್ನಿದಿನೆ |
| Whisper, padded | ವವತುಂದು ಸಾಮಾನ್ಯವದಂತು ಒಂದು ವಿಚಾರತಂದಿದಿನೆ |
| Prisma, padded | ಇವತ್ತೊಂದು ಸಾಮಾನ್ಯವಾದಂಥ ಒಂದು ವಿಚಾರ ತಂದಿದ್ದೀನಿ |

That last row is also why Prisma ended up as the main transcriber.

## Running it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt       # needs ffmpeg too
cp .env.example .env                       # HF_TOKEN + GNANI_API_KEY
# accept the terms for pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0 on Hugging Face

python run_pipeline.py --limit-files 3     # quick test
python run_pipeline.py                     # everything
python run_pipeline.py --from validate     # re-score in seconds after changing a threshold
python scripts/audit.py 20 kn              # listen and judge clips blind
python scripts/audit_report.py             # turns those judgements into numbers
```

Every stage caches its output, so a crash at 3 am doesn't mean starting again, and
changing a threshold doesn't mean re-running four hours of models. All the
thresholds live in `pipeline/config.py` with a comment on why each one is what it is,
and every run saves its settings and package versions in `output/run_config.json`.

What you get:

```
output/manifest.jsonl          one line per clip: everything below
output/dataset/*.jsonl         accepted clips, split by speaker
output/needs_review.csv        the queue for people, with both transcripts and a blank column to correct
output/summary.json            the numbers above
audit/                         my verdicts and the report
```

The audio clips themselves (~550 MB) are shared separately.

## The seven questions

### 1. Cutting long multi-speaker recordings into utterances

First everything becomes 16 kHz, mono, 16-bit. Stereo files get looked at before
being mixed down: if the two channels hold different people (agent and customer),
each channel becomes its own track, which separates the speakers for free. Four of
the five stereo files were like that. The fifth had the same audio on both
channels, so it was merged.

Silero VAD finds the speech, pyannote finds who's speaking when, and the two are
combined. Pieces from the same speaker with less than 0.6 s between them get joined.
Anything over 15 s is cut at its quietest moment so clips don't end mid-word.
Anything under 0.5 s goes. Each clip also records how much of it overlaps someone
else.

### 2. Language ID, including short turns

An acoustic model (MMS-LID, 126 languages) labels each clip, limited to the
languages you'd expect in Indian audio. Short turns are the hard part: two seconds
of "ಆ ದಿನ ನಂಗ್ ಗೊತ್ತಾಯ್ತು" doesn't give a model much to work with. So each
speaker's main language is worked out from their longer, confident clips, and a
short or unsure clip borrows it and is transcribed again in that language (718
clips). A clip that is *confidently* in a different language keeps its label and
goes to a person, because that might be real code-switching.

### 3. Transcripts

Prisma v3 does the main transcript, in verbatim mode so "six hundred" stays as
words and the text matches what was said. English is allowed alongside the main
language for code-mixed speech. Whisper (large-v3-turbo) transcribes the same clip
independently, and so does MMS-1B-all; the router then uses whichever of the two is
the better second opinion for that language. All three transcripts are kept in the
manifest, plus a normalised version of the main one without punctuation for training
code that wants it.

### 4. Is a transcript good enough to train on?

Each clip gets a score from 0 to 1 built from things that don't depend on trusting
the transcriber: signal-to-noise ratio, language ID confidence, whether the amount
of text fits the length of the audio, and overlap. Where the chosen second opinion
is a strong reference (Hindi, Kannada, Bengali), agreement with it carries the most
weight. Where it's weaker (Tamil, Gujarati), agreement only nudges the score. Above 0.75 with no red flags means
accepted. Below 0.4 or any hard failure means rejected. In between goes to a person.

On top of that, 5% of accepted clips per language are sampled at random for a
person to check (20% for any language without a usable cross-check). That keeps the
accuracy numbers honest as more data goes through.

### 5. Catching wrong, incomplete or made-up transcripts

| Check | What it catches |
|---|---|
| Text in the wrong script for the language | wrong language, transliteration, translation (one clip came back in Georgian letters) |
| The same phrase repeated over and over | the model looping ("ખ્ળ ખ્ળ ખ્ળ…") |
| Far more words than the audio could hold | invented text |
| Far too little text for a long clip | missed speech |
| "thank you for watching", "subscribe"… | Whisper's favourite things to say over silence |
| Prisma and the chosen second opinion disagree (strong reference) | one of them is wrong |
| Identical audio twice | the same clip leaking into both train and test |

### 6. When the signals disagree

I wrote these as explicit rules instead of hoping a weighted sum sorts it out:

- A hard failure always wins. Perfect agreement can't rescue a transcript that loops or is in the wrong script.
- Both systems agree closely but the audio is noisy: accept it and flag the noise. Two independent models writing the same thing beats a noise estimate.
- Prisma disagrees with a strong second opinion (Whisper on Hindi, MMS on Kannada and Bengali): a person decides, with both versions side by side.
- Prisma disagrees with a weaker one (MMS on Tamil and Gujarati): noted and it lowers the score, but it isn't enough on its own.
- Whisper says one language, MMS says another: MMS wins. Whisper's guess is recorded but not acted on.
- A clip is more than half covered by another speaker: dropped. There were 310 of these, adding up to 7 minutes, and they aren't worth a person's time.

Every reason ends up in the manifest, so you can always see why a clip landed where it did.

### 7. Metadata per clip

Where it came from (source file, channel, start and end time), what the audio is
like (duration, sample rate, original format, SNR, clipping, a fingerprint for
duplicates), who's speaking (speaker ID, how they were separated, overlap), the
language (label, confidence, top three guesses, whether it was borrowed from the
speaker), both transcripts and every score computed from them, and the decision
with its reasons, QA flag and split. The start and end times mean any clip can be
cut again from the original, and keeping every score means the rules can be
re-tuned without running a single model again.

## Training Prisma on Prisma's output

If this data goes back into training Prisma, there's an obvious risk: Prisma
learning its own mistakes. That's why a Prisma transcript only gets through when the
other checks pass, why the clips where it's unsure go to people (those corrected
clips are the most useful ones to train on), and why the test split needs to be
fully checked by people. Otherwise the test score is just Prisma grading itself.

## Would it scale?

The structure does. Every file and clip is processed independently and results are
cached, so it splits across machines with a job queue. VAD throws away silence (13%
of this audio) before any expensive model runs, and the cost per hour is known.

The run itself doesn't prove it, though. On my laptop, 5.5 hours of audio took about
4 hours, plus 23 minutes for the MMS pass. Doing a thousand hours needs the part I didn't build yet: a queue spreading
files across GPU machines, batched Whisper, and parallel Prisma calls.

## What I'd do next

1. **Back every router choice with human-checked transcripts.** Right now only
   Kannada's choice is; the others rest on closeness to Prisma. With ~100 verified
   clips per language, the router could also weigh in more candidates (AI4Bharat
   IndicConformer) and use Prisma's own language detection as a third vote.
2. Get native speakers to audit every language, around 100 clips each, and set
   thresholds from that rather than from my one language.
3. Match speakers across recordings, so the same person can't land in train and
   test via two different files.
4. Catch near-duplicates (re-encoded or trimmed copies), not just identical ones.
