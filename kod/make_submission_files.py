"""submission/highlights.docx ve submission/cover_letter.docx üretir. Kullanım: python -I kod/make_submission_files.py
Highlights kuralı (Signal Processing yazar kılavuzu, 1 Aralık 2026'da okundu): 3-5 madde, her biri en çok 85 karakter."""
import os, sys
from docx import Document
from docx.shared import Pt

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "submission")
os.makedirs(OUT, exist_ok=True)

TITLE = "Does beneficial noise need to be learned? An equal-energy study of input noise in audio-visual fusion"

HIGHLIGHTS = [
    "Learned and random input noise are compared at the same expected energy",
    "Random-level input noise raises accuracy under corrupted audio-visual inputs",
    "A loss-minimising generator moves noise away from the band holding the signal",
    "Learning the noise gave no gain over random noise that survives correction",
    "Zeroing a modality in training reduces the collapse under modality removal",
]

LETTER = [
    "[Date of submission]",
    "To the Guest Editors, Dr. Hongyuan Zhang, Prof. Xuelong Li and Prof. Feiping Nie, and the Editor-in-Chief\n"
    "Signal Processing, special issue \"Beneficial Noise Processing in Multimodal Signal Processing\" "
    "(article type: VSI: Benef. Noise Processing)",
    "Dear Editors,",
    f"I submit the original research article \"{TITLE}\" for consideration in the special issue.",
    "The article asks one question: does learning the noise gain anything over adding random noise of the same energy? "
    "It studies noise added to the input signals of audio-visual classifiers, where energy and frequency content can be "
    "controlled exactly. Learned allocations of noise over frequency bands and modalities are compared with random noise "
    "and with fixed rules under the same energy, on three datasets with five seeds and on a fourth, larger dataset under "
    "a reduced protocol, with twelve corrupted test conditions. An adaptation of variational positive-incentive noise is "
    "also tested, under a plan written before its results.",
    "The main findings are largely negative for learning: adding input noise of random level improves robustness, clearly so "
    "on two of the datasets, and none of the learned forms studied shows a gain over random noise in the mean corruption accuracy that survives "
    "correction for multiple comparisons. A spectral analysis offers an explanation that is consistent with the "
    "measurements but was not tested by intervention. The article also proposes a simple parameter-free rule, whose "
    "average gain over white noise is not significant.",
    "I would like to state the main limitation openly. The variational positive-incentive noise experiments cover "
    "image classification in the authors' own training settings (Fashion-MNIST, CIFAR-10) and an adaptation of the "
    "method to audio-visual data; in both, the generator's noise stayed small and gave no gain. They should not be "
    "read as evidence against positive-incentive noise in general.",
    "The work relates to the special-issue topics of noisy augmentation for signals, positive-incentive noise, noisy "
    "multimodal model training and explainable analysis of beneficial noise.",
    "The manuscript has not been published previously and is not under consideration elsewhere. I am the sole author. "
    "I declare no competing interests, and the research received no specific funding. The use of a generative AI tool "
    "(Claude, Anthropic) in running experiments and drafting the manuscript is declared in the manuscript. Code and "
    "per-run results are available at https://github.com/ofsaritas/equal-energy-av-noise.",
    "Sincerely,",
    "Ömer Faruk Sarıtaş\nDepartment of Computer Engineering, Kayseri University, Kayseri 38280, Turkey\n"
    "omer@kayseri.edu.tr\nORCID: 0000-0003-2383-3059",
]


def doc(paragraphs, name, bullets=False, heading=None):
    d = Document()
    d.styles["Normal"].font.name = "Times New Roman"
    d.styles["Normal"].font.size = Pt(11)
    if heading:
        d.add_heading(heading, level=1)
    for p in paragraphs:
        d.add_paragraph(p, style="List Bullet" if bullets else None)
    d.save(os.path.join(OUT, name))
    print("yazıldı", name)


bad = [h for h in HIGHLIGHTS if len(h) > 85]
assert 3 <= len(HIGHLIGHTS) <= 5 and not bad, bad
for h in HIGHLIGHTS:
    print(len(h), h)
doc(HIGHLIGHTS, "highlights.docx", bullets=True, heading="Highlights")
doc(LETTER, "cover_letter.docx")
print("mektup sözcük:", sum(len(p.split()) for p in LETTER))
