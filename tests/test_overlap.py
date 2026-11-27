from scripts.check_overlap import exact_matches, manuscript_body, shingles, words, windows
import pytest


def test_pdf_body_keeps_caption_and_table_but_strips_page_footer_and_bibliography():
    text = ("Title\nAuthors\n    Abstract\nAlpha\nTable 1\n7\nConfi-\n\n    1\n\f"
            "dence bounds.\nReferences\nNamed publication\n2\n")
    tokens = words(manuscript_body(text))
    assert tokens == ["alpha", "table", "1", "7", "confidence", "bounds"]



@pytest.mark.parametrize("heading", ["A   TrustCourt-RAG reference architecture", "A\n\nTrustCourt-RAG reference architecture"])
def test_reference_architecture_after_bibliography_is_screened(heading):
    extracted = "Abstract\nDeadline\nReferences\nBibliography item\n1\n\f" + heading + "\nAudit trail\n2\n"
    tokens = words(manuscript_body(extracted))
    assert "bibliography" not in tokens and "item" not in tokens
    assert tokens[-2:] == ["audit", "trail"]


def test_ambiguous_heading_refuses_to_silently_truncate_the_manuscript():
    with pytest.raises(ValueError, match="headings"):
        manuscript_body("Abstract\nReferences\nBody\nReferences\nBibliography")


def test_citation_pointers_and_soft_hyphens_do_not_hide_a_copied_phrase():
    original = "Filing windows follow the current rule for each application."
    copy = "Filing win-\ndows follow [3, 9–10] the cur\u00adrent rule for each application."
    assert words(original) == words(copy)
    assert exact_matches(words(copy), shingles(words(original))) == [0, 1]


def test_fingerprint_windows_include_an_end_aligned_full_window():
    tokens = [str(i) for i in range(91)]
    slices = windows(tokens, 80, 26)
    assert [i for i, _ in slices] == [0, 11]
    assert slices[-1][1].split()[-1] == "90"


def test_two_column_pdf_preserves_the_left_conclusion_and_cuts_the_right_bibliography(tmp_path):
    import matplotlib.pyplot as plt
    from scripts.check_overlap import extract_manuscript

    fig = plt.figure(figsize=(6, 8))
    fig.text(.5, .94, "Example article", ha="center")
    fig.text(.5, .89, "Abstract", ha="center")
    fig.text(.5, .84, "A full width abstract runs across both columns on this page.", ha="center")
    fig.text(.10, .70, "Left column first")
    fig.text(.56, .70, "Right column begins")
    fig.text(.10, .62, "eight authentic words")
    fig.text(.56, .62, "References")
    fig.text(.10, .59, "survive across two lines here")
    fig.text(.56, .59, "Publicationexcluded")
    fig.text(.10, .35, "Conclusion and disclosure")
    fig.text(.5, .03, "1", ha="center")
    pdf = tmp_path / "paper.pdf"
    fig.savefig(pdf)
    plt.close(fig)

    expected = words("A full width abstract runs across both columns on this page. "
                     "Left column first eight authentic words survive across two lines here "
                     "Conclusion and disclosure Right column begins")
    for stream in extract_manuscript(pdf).values():
        assert stream == expected


def test_missing_geometry_footer_is_reported_instead_of_clipping_figure_values():
    import xml.etree.ElementTree as ET
    from scripts.check_overlap import page_regions

    page = ET.fromstring('<page width="600" height="840"><block xMin="97" xMax="103" '
                         'yMin="215" yMax="225"><word>1</word></block></page>')
    with pytest.raises(ValueError, match="page footer"):
        page_regions(page, 1)
