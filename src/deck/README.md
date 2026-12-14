# Presentation deck generator

Rebuilds `reports/ABC_Credit_Loan_Approval_Chatbot_ZDA25M012.pptx`: 11 slides in standard order, one embedded demo video (slide 9), and speaker notes for the presentation. Every number on the slides is copied from `reports/*.md` / `reports/*.json`.

| File | Purpose |
|---|---|
| `bike_art.js` | Draws the two-wheeler illustrations (`hero_bike.png`, `bike_end.png`) as SVG and rasterises them |
| `build_presentation.js` | Builds the deck with pptxgenjs and applies the theme colours |
| `render.py` | Exports every slide to PNG through installed PowerPoint (COM), for visual checks |
| `make_short_deck.py` | Makes the 9-slide copy `reports/ABC_Credit_Loan_Approval_Chatbot_ZDA25M012_9_slides.pptx` by keeping slides unchanged (default: all but Agenda and Thank You) |

## Rebuild (from an empty working folder)

```bash
npm install pptxgenjs react-icons react react-dom sharp
pip install imageio-ffmpeg comtypes          # ffmpeg for the video, comtypes for render.py
cp <project>/src/deck/*.js <project>/src/deck/render.py .
cp <project>/reports/figures/iitm_crest.png .
FF=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
$FF -i <project>/submission/demo.webm -c:v libx264 -pix_fmt yuv420p -crf 22 -movflags +faststart -an demo.mp4
$FF -ss 25.5 -i demo.mp4 -frames:v 1 poster.png    # video cover: the "Approve in principle" screen
node bike_art.js
PPTX_SKILL_DIR=<pptx skill folder> NODE_PATH=./node_modules node build_presentation.js
python render.py ABC_Credit_Loan_Approval_Chatbot_ZDA25M012.pptx render
```

## 9-slide version

```bash
python src/deck/make_short_deck.py reports/ABC_Credit_Loan_Approval_Chatbot_ZDA25M012.pptx \
    reports/ABC_Credit_Loan_Approval_Chatbot_ZDA25M012_9_slides.pptx --skill-dir <pptx skill folder>
```

It keeps slides 1 and 3–10 of the 11-slide deck, including the charts, video and speaker notes. The slide numbers, section list and slide count are updated. Pass `--keep` to choose other slides.

`PPTX_SKILL_DIR` points to the pptx skill folder that provides `scripts/apply_theme.js`, which writes the theme colours into the deck. The video is converted from WebM to H.264 MP4 because PowerPoint plays MP4 on every Windows machine.
