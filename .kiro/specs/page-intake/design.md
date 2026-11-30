# Design: Page intake

## Approach
`backend/ghostwriter/intake.py`, OpenCV + NumPy, no learning.

1. `load_gray(bytes)`: `cv2.imdecode` grayscale; `ValueError` if undecodable.
2. `binarize`: 3×3 Gaussian blur, Otsu, ink = dark.
3. `estimate_skew`: try −5°…+5° in 0.25° steps; score = sum of squared row-histogram
   counts of the rotated ink coordinates (sharp text rows score high). Return 0 unless
   (a) the page has ≥ 12 separate ink marks, (b) |best| ≥ 0.5°, and (c) the best angle
   is ≥ 10% sharper than 0°. These three guards are what make intake stable.
4. `rotate(gray, −angle)` with a white border, then re-binarize.
5. `find_lines`: runs of rows containing ink; merge gaps ≤ 25% of the median run height
   (vowel marks above or below an outline stay in the line).
6. `cut_words`: runs of columns containing ink inside the band; merge gaps narrower than
   35% of the band height. Each word box is tight in y within the band.
7. `Segmentation.crop(word)`: grayscale crop with 4 px white padding, for the reader.

## Interfaces
```python
segment(gray, deskew=True, line_gap=None, word_gap=None) -> Segmentation
Segmentation(image, ink, angle, lines: list[LineBox(y, h, words: tuple[WordBox])])
```

## Correctness properties
- **Property 1 (P-INTAKE-1): every ink pixel in exactly one box.** *For any* page, after
  `segment`, each ink pixel of the deskewed page is covered by exactly one word box.
  **Validates: Requirements 2.3, 2.4**
- **Property 2 (P-INTAKE-2): stable intake.** *For any* straight page, `segment` returns
  angle 0, and `segment(segment(page).image)` returns identical boxes.
  *For any* page at all, re-segmenting intake's own output changes nothing.
  **Validates: Requirement 2.2**

## Why projections and not connected components
Printed Gregg leaves wide, regular gaps between outlines. Column projection with a
relative gap threshold keeps disjoined strokes and vowel marks with their outline,
where connected components would split them. Fallback when cutting fails on real
pages (architecture risk table): let the user drag word boxes in the review screen.

## Testing
`backend/tests/test_intake_properties.py`, Hypothesis-generated pages of baseline-aligned
ink blobs; plus a fixed 3° skew test.
