"""End-to-end smoke tests for the engine (offline)."""
from pathlib import Path

from authoring_engine.engine.critic import Critic
from authoring_engine.engine.drafter import Drafter
from authoring_engine.engine.llm import MockModel
from authoring_engine.engine.planner import Planner
from authoring_engine.knowledge.analyze import analyze_text
from authoring_engine.knowledge.graph import KnowledgeGraph
from authoring_engine.knowledge.ingest import ingest_directory, ingest_text
from authoring_engine.knowledge.organize import salience_rank, taxonomy_tag
from authoring_engine.knowledge.store import KnowledgeStore
from authoring_engine.parameters.profiles import Profile, load_profile, merge_profiles


def test_knowledge_store_round_trip(tmp_path):
    store = KnowledgeStore()
    ingest_text(store, "A locksmith answers a call at 3am. The phone is beige; the cord is curled.")
    ingest_text(store, "Snow that doesn't reach the ground. Fluorescent light over a kitchen sink.")
    assert store.stats()["documents"] == 2

    out = store.retrieve("locksmith phone", k=3)
    assert out and "locksmith" in out[0][0].text

    path = tmp_path / "k.json"
    store.save(path)
    loaded = KnowledgeStore.load(path)
    assert loaded.stats()["documents"] == 2


def test_analysis_pulls_motifs_and_themes():
    text = ("The mother left the porch light on. She remembered the photograph in the drawer. "
            "The snow did not reach the ground.")
    a = analyze_text(text)
    assert "memory" in a.themes
    assert "kinship" in a.motifs or "weather" in a.motifs or "memory" in a.motifs


def test_graph_centrality_orders_top_motifs():
    store = KnowledgeStore()
    ingest_text(store, "A door, a window, a stair, a hallway. Snow at the threshold.")
    ingest_text(store, "Stove, sink, bowl, spoon. A photograph in the drawer.")
    g = KnowledgeGraph()
    for doc in store.documents.values():
        a = analyze_text(doc.text)
        g.ingest_analysis(doc.id, a.entities, a.motifs, a.themes)
    top_motifs = g.top("motif", k=3)
    assert top_motifs, "expected at least one motif"


def test_planner_produces_beats_with_target_words():
    profile = load_profile(Path("examples/profiles/carverian.json"))
    planner = Planner(seed=1)
    plan = planner.plan(
        "A locksmith answers a call at 3am that turns out to be from his daughter, "
        "who has been missing for ten years.",
        profile,
    )
    assert plan.beats
    assert sum(b.target_words for b in plan.beats) >= 0.7 * plan.target_words


def test_drafter_offline_produces_output():
    profile = load_profile(Path("examples/profiles/carverian.json"))
    planner = Planner(seed=1)
    plan = planner.plan(
        "He keeps a key he calls the small one, though it isn't.",
        profile,
    )
    drafter = Drafter(profile, model=MockModel(seed=0))
    result = drafter.draft(plan)
    assert result.text.strip()
    assert result.beats
    assert result.word_count > 0


def test_critic_returns_scores_in_range():
    profile = load_profile(Path("examples/profiles/carverian.json"))
    critic = Critic(profile)
    report = critic.review("A short draft. The light was on. He answered the phone. He did not speak.")
    for score in (
        report.word_count_score,
        report.sentence_length_score,
        report.adverb_density_score,
        report.motif_coverage_score,
        report.theme_coverage_score,
        report.show_vs_tell_score,
        report.cliche_score,
        report.consistency_score,
        report.overall,
    ):
        assert 0.0 <= score <= 1.0


def test_profile_merge_resolves_overrides():
    a = Profile(name="a")
    a.set("style.sentence_length_mean", 10)
    b = Profile(name="b")
    b.set("style.sentence_length_mean", 22)
    merged = merge_profiles(a, b)
    assert merged.get("style.sentence_length_mean") == 22


def test_taxonomy_tags_documents():
    store = KnowledgeStore()
    ingest_text(store, "Mother, father, a kitchen, a photograph; the snow did not reach the ground.")
    tags = taxonomy_tag(store)
    assert any("theme:" in t or "motif:" in t for t in next(iter(tags.values())))


def test_directory_ingest_smoke():
    store = KnowledgeStore()
    docs = ingest_directory(store, "examples/seed_knowledge")
    assert docs
    out = store.retrieve("snow workshop", k=3)
    assert out
