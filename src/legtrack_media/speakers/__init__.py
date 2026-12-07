"""Speaker pipeline — voice embeddings + evidence layer + centroid logic.

Empty for slice C step 1. Modules land at plan step 3:

    speakers/embeddings.py   — SpeechBrain ECAPA-TDNN extraction
    speakers/profiles.py     — centroid CRUD + cosine match
    speakers/evidence/       — chair_recognition, roll_call, self_intro
"""
