import os
import shutil
import csv
import lucene
import nltk
from java.nio.file import Paths
from nltk.corpus import wordnet

from org.apache.lucene.analysis.standard import StandardAnalyzer
from org.apache.lucene.store import FSDirectory
from org.apache.lucene.index import (
    IndexWriter, IndexWriterConfig, DirectoryReader, Term
)
from org.apache.lucene.document import Document, TextField, StringField, Field
from org.apache.lucene.search import (
    IndexSearcher, TermQuery, WildcardQuery, BooleanQuery, BooleanClause,
    FuzzyQuery, BoostQuery
)
from org.apache.lucene.queryparser.classic import MultiFieldQueryParser, QueryParser
from org.apache.lucene.search.similarities import BM25Similarity


nltk.download('wordnet')

lucene.initVM(vmargs=['-Djava.awt.headless=true'])

TSV_FILE = "input.tsv"
INDEX_DIR = "lucene_dino_index"

# CREATE INDEX
def create_index():
    print("=" * 80)
    print("CREATE INDEX")
    print("=" * 80)

    if os.path.exists(INDEX_DIR):
        shutil.rmtree(INDEX_DIR)

    directory = FSDirectory.open(Paths.get(INDEX_DIR))
    analyzer = StandardAnalyzer()
    config = IndexWriterConfig(analyzer)
    config.setOpenMode(IndexWriterConfig.OpenMode.CREATE)

    writer = IndexWriter(directory, config)
    doc_count = 0

    with open(TSV_FILE, "r", encoding="utf-8") as tsvfile:
        reader = csv.DictReader(tsvfile, delimiter="\t")

        for row in reader:
            doc = Document()

            def add_text_field(field):
                val = row.get(field, "").strip()
                if val:
                    doc.add(TextField(field, val, Field.Store.YES))

            def add_exact_field(field):
                val = row.get(field, "").strip()
                if val:
                    doc.add(StringField(field, val, Field.Store.YES))

            add_text_field("name")
            add_exact_field("area")
            add_exact_field("time_period")
            add_text_field("classification")
            add_text_field("description")
            add_exact_field("length")
            add_exact_field("weight")
            add_exact_field("wingspan")
            add_exact_field("fossil_range_wiki")
            add_text_field("description_wiki")
            add_text_field("discovery_wiki")
            add_text_field("classification_wiki")
            add_exact_field("source_link")

            writer.addDocument(doc)
            doc_count += 1

    writer.commit()
    writer.close()

    print(f"Indexed documents: {doc_count}")

def get_wordnet_synonyms(word):
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonyms.add(lemma.name())
    return list(synonyms)


def smart_search(user_query):
    directory = FSDirectory.open(Paths.get(INDEX_DIR))
    reader = DirectoryReader.open(directory)
    searcher = IndexSearcher(reader)

    bm25 = BM25Similarity(k1=1.4, b=0.65)
    searcher.setSimilarity(bm25)

    analyzer = StandardAnalyzer()

    TEXT_FIELDS = [
    "name", "classification", "description",
    "description_wiki", "classification_wiki", "discovery_wiki"
    ]

    EXACT_FIELDS = [
        "area", "time_period", "length", "weight", "wingspan", "fossil_range_wiki"
    ]

    BOOSTS = {
        "name": 6.0,
        "classification": 1.0,
        "classification_wiki": 1.0,
        "description": 3.5,
        "description_wiki": 1.5,
        "area": 4.0,
        "time_period": 3.0,
        "discovery_wiki": 1.5,
        "fossil_range_wiki": 1.0,
        "length": 1.0,
        "weight": 1.0,
        "wingspan": 1.0
    }

    # SYNONYM EXPANSION USING WORDNET
    expanded_terms = []
    for word in user_query.lower().split():
        expanded_terms.append(word)
        synonyms = get_wordnet_synonyms(word)
        expanded_terms.extend(synonyms)

    expanded_query = " ".join(expanded_terms)

    # MULTIFIELD PARSER
    parser = MultiFieldQueryParser(TEXT_FIELDS, analyzer)
    parser.setAllowLeadingWildcard(True)
    parser.setDefaultOperator(QueryParser.Operator.OR)

    main_query = MultiFieldQueryParser.parse(parser, expanded_query)

    # BOOSTED FIELD QUERIES
    boosted_main_builder = BooleanQuery.Builder()
    for field in TEXT_FIELDS:
        field_query = MultiFieldQueryParser.parse(parser, f"{field}:({expanded_query})")
        boosted_main_builder.add(
            BoostQuery(field_query, BOOSTS[field]),
            BooleanClause.Occur.SHOULD
        )
    boosted_main_query = boosted_main_builder.build()

    # FUZZY MATCHING
    fuzzy_builder = BooleanQuery.Builder()
    for word in expanded_terms:
        if len(word) > 3:
            for field in TEXT_FIELDS:
                fuzzy_builder.add(
                    BoostQuery(FuzzyQuery(Term(field, word), 1),
                               BOOSTS[field] * 0.7),
                    BooleanClause.Occur.SHOULD
                )
    fuzzy_query = fuzzy_builder.build()

    # WILDCARD MATCHING
    wildcard_builder = BooleanQuery.Builder()
    for word in expanded_terms:
        if 3 <= len(word) <= 6:
            for field in TEXT_FIELDS:
                wildcard_builder.add(
                    BoostQuery(WildcardQuery(Term(field, word + "*")),
                               BOOSTS[field] * 0.5),
                    BooleanClause.Occur.SHOULD
                )
    wildcard_query = wildcard_builder.build()

    # EXACT MATCH FIELDS
    exact_builder = BooleanQuery.Builder()
    for word in expanded_terms:
        for field in EXACT_FIELDS:
            exact_builder.add(
                BoostQuery(TermQuery(Term(field, word)), BOOSTS[field]),
                BooleanClause.Occur.SHOULD
            )
    exact_query = exact_builder.build()

    # FINAL QUERY
    final_query = BooleanQuery.Builder() \
        .add(boosted_main_query, BooleanClause.Occur.SHOULD) \
        .add(fuzzy_query, BooleanClause.Occur.SHOULD) \
        .add(wildcard_query, BooleanClause.Occur.SHOULD) \
        .add(exact_query, BooleanClause.Occur.SHOULD) \
        .build()

    # SEARCH
    results = searcher.search(final_query, 10)

    print(f"\nQUERY → {user_query}")
    print(f"Expanded Query: {expanded_query}")
    print(f"Results: {results.totalHits.value()}\n")

    for i, hit in enumerate(results.scoreDocs, 1):
        doc = searcher.storedFields().document(hit.doc)
        print(f"{i}. {doc.get('name')} | URL: {doc.get('source_link')} | Score: {hit.score:.2f}")

    reader.close()


# MAIN

if __name__ == "__main__":
    create_index()

    smart_search("tri*")
    smart_search("ankylosauru")
    smart_search("late jurassic theropod")
    smart_search("tyrannosaurus imperator")
    smart_search("longest dinosaur name")
    smart_search("the oldest dinosaur so far")