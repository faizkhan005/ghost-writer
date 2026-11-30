# Requirements: Doubt gate and constrained checker (components 7, 8; Option C only)

## Introduction
Send only the doubtful words to a vision-language model that may choose from the
decoder's candidates but may never invent a word. Source: architecture doc Option C
steps 2–4; properties "Checker cannot invent", QR-3.

## Requirement 1: Doubt gate
#### Acceptance criteria
1. WHEN a word's margin is below the doubt threshold and it has at least two candidates THE SYSTEM SHALL send it to the checker.
2. THE SYSTEM SHALL not send pinned words or confident words to the checker.
3. THE SYSTEM SHALL send all doubtful words on a page in a single checker call.

## Requirement 2: Constrained answer
**User story:** As an archivist, I want the big model to settle doubt without making things up, so that every word stays traceable to the dictionary.

#### Acceptance criteria
1. THE SYSTEM SHALL show the checker the word picture, the decoded sentence with the word blanked, and a numbered list of at most 10 candidates.
2. WHEN the checker answers THE SYSTEM SHALL accept only an index within the candidate list; any other answer SHALL be ignored. (checker cannot invent)
3. THE checker service SHALL constrain generation to the strings "1".."n" (vLLM structured outputs `choice`), with a digits-only logits mask as the fallback.

## Requirement 3: Vote
#### Acceptance criteria
1. WHEN the checker picks a candidate THE SYSTEM SHALL add its vote as a third score next to the reader and the language model, and re-decode that sentence.
2. THE SYSTEM SHALL show which words the checker voted on ("the checker caught it").

## Requirement 4: Degrade gracefully
#### Acceptance criteria
1. WHEN the checker is unreachable or out of credits THE SYSTEM SHALL turn the checker off for that page and still return the decoder's reading, with a note.
2. THE checker SHALL run on a GPU container that sleeps when idle, so a page costs about $0.002.
