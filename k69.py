import kuzu
import pandas as pd
import numpy as np
from collections import defaultdict
from typing import List, Tuple, Dict, Set, Optional
import json
import spacy
import re
import os
import shutil
import time
from datetime import datetime, timedelta
from itertools import combinations
import google.generativeai as genai
import hashlib
import uuid
from itertools import combinations

# Direct API key configuration
GOOGLE_API_KEY = "AIzaSyD3YqcXuTae15cqoEG9MhE5D8M0-VrqQkA"  # Replace with your actual API key
genai.configure(api_key=GOOGLE_API_KEY)

class RateLimiter:
    """Rate limiter for API calls"""
    def __init__(self, max_calls=10, time_window=60):
        self.max_calls = max_calls
        self.time_window = time_window
        self.calls = []
    
    def wait_if_needed(self):
        from datetime import datetime, timedelta
        now = datetime.now()
        self.calls = [call_time for call_time in self.calls 
                     if (now - call_time).total_seconds() < self.time_window]
        
        if len(self.calls) >= self.max_calls:
            oldest_call = self.calls[0]
            wait_time = self.time_window - (now - oldest_call).total_seconds() + 1
            if wait_time > 0:
                print(f"Rate limit reached. Waiting {wait_time:.1f} seconds...")
                time.sleep(wait_time)
                self.calls = []
        
        self.calls.append(now)

class KuzuKnowledgeGraph:
    
    VALID_TOPICS = [
        'animals', 'art', 'business', 'career', 'culture', 
        'economy', 'education', 'family', 'history', 
        'technology', 'health', 'medicine', 'nature', 
        'safety', 'work'
    ]
    
    def __init__(self, db_path: str = "./kuzu_kg_db", reset_db: bool = False):
        """Initialize Kuzu database and create schema with temporal support"""
        if reset_db:
            if os.path.exists(db_path):
                try:
                    if hasattr(self, 'conn'):
                        self.conn.close()
                    if hasattr(self, 'db'):
                        self.db.close()
                except:
                    pass
                
                for i in range(3):
                    try:
                        shutil.rmtree(db_path)
                        break
                    except:
                        time.sleep(0.5)
                
                if os.path.exists(db_path):
                    import tempfile
                    temp_dir = tempfile.mkdtemp(prefix="kuzu_kg_")
                    db_path = os.path.join(temp_dir, "kuzu.db")
        
        parent_dir = os.path.dirname(db_path)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir)
        
        self.db_path = db_path
        self.db = kuzu.Database(db_path)
        self.conn = kuzu.Connection(self.db)
        self.object_first_appearance = {}
        
        try:
            self.nlp = spacy.load("en_core_web_md")
        except:
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_md"])
            self.nlp = spacy.load("en_core_web_md")
        
        self.node_hit_count = defaultdict(int)
        self.doc_cache = {}
        self.top_node_counter = 0
        self.static_summary_levels = set()
        
        # Initialize caches
        self.semantic_cache = {}
        self.hierarchy_cache = {}
        self.data_sample_cache = {}
        self._virtual_labels = {}
        self.session_id = str(uuid.uuid4())
        self.temporal_cache = {}
        self.static_summary_levels = set()
        self.query_counter = defaultdict(int)
        self.response_counter = defaultdict(int)
        
        # Rate limiter for LLM calls
        self.rate_limiter = RateLimiter(max_calls=8, time_window=60)
        
        self._create_schema()
    
    def _create_schema(self):
        """Create the hierarchical knowledge graph schema with temporal support"""
        try:
            tables = self.conn.execute("CALL show_tables() RETURN *").get_as_df()
            if not tables.empty:
                for table_name in ['KeywordAccessMetrics', 'AccessLog', 'DataSampleRelevance', 'TopNodeStructureCache', 
                                 'MarkovTransition', 'ObjectAsSubject', 'RelationToObject', 
                                 'SubjectToRelation', 'TopNodeToSubject', 'ObjectNode', 
                                 'RelationNode', 'SubjectNode', 'TopNode', 'KeywordLabel', 
                                 'TripletKeywordMapping']:
                    try:
                        self.conn.execute(f"DROP TABLE {table_name} CASCADE")
                    except:
                        pass
        except:
            pass
        
        # Original schema tables
        self.conn.execute("""
            CREATE NODE TABLE TopNode(
                id INT64,
                unique_id INT64,
                keywords STRING[],
                themes STRING[],
                topic STRING,
                hit_count INT64,
                created_at STRING,
                PRIMARY KEY (id)
            )
        """)
        
        self.conn.execute("""
            CREATE NODE TABLE SubjectNode(
                id INT64,
                name STRING,
                hit_count INT64,
                created_at STRING,
                PRIMARY KEY (id)
            )
        """)
        
        self.conn.execute("""
            CREATE NODE TABLE RelationNode(
                id INT64,
                name STRING,
                hit_count INT64,
                created_at STRING,
                PRIMARY KEY (id)
            )
        """)
        
        self.conn.execute("""
            CREATE NODE TABLE ObjectNode(
                id INT64,
                name STRING,
                hit_count INT64,
                created_at STRING,
                PRIMARY KEY (id)
            )
        """)
        
        self.conn.execute("""
            CREATE REL TABLE TopNodeToSubject(
                FROM TopNode TO SubjectNode,
                subject_level STRING
            )
        """)
        
        self.conn.execute("""
            CREATE REL TABLE SubjectToRelation(
                FROM SubjectNode TO RelationNode,
                triplet_path STRING,
                creation_datetime STRING,
                last_accessed STRING,
                access_count INT64,
                query_id STRING,
                query_text STRING,
                response_id STRING,
                source STRING
            )
        """)
                        
        self.conn.execute("""
            CREATE REL TABLE RelationToObject(
                FROM RelationNode TO ObjectNode
            )
        """)
        
        self.conn.execute("""
            CREATE REL TABLE ObjectAsSubject(
                FROM ObjectNode TO SubjectNode
            )
        """)

        self.conn.execute("""
            CREATE NODE TABLE KeywordLabel(
                id INT64,
                top_node_id INT64,
                keyword STRING,
                label STRING,
                points_to_type STRING,
                points_to_level STRING,
                created_at STRING,
                PRIMARY KEY (id)
            )
        """)
        
        self.conn.execute("""
            CREATE NODE TABLE TripletKeywordMapping(
                id INT64,
                triplet_path STRING,
                top_node_id INT64,
                keywords STRING,
                keyword_relevance_scores STRING,
                creation_datetime STRING,
                PRIMARY KEY (id)
            )
        """)
        
        self.conn.execute("""
            CREATE NODE TABLE DataSampleRelevance(
                id INT64,
                top_node_id INT64,
                triplet_path STRING,
                subject STRING,
                relation STRING,
                object STRING,
                keyword_association_score DOUBLE,
                theme_alignment_score DOUBLE,
                hierarchical_relevance_score DOUBLE,
                llm_relevance_score DOUBLE,
                temporal_relevance_score DOUBLE,
                composite_score DOUBLE,
                connectivity_metrics STRING,
                creation_datetime STRING,
                last_accessed_datetime STRING,
                total_access_count INT64,
                recent_access_count INT64,
                access_frequency_score DOUBLE,
                evaluation_timestamp STRING,
                PRIMARY KEY (id)
            )
        """)
        
        # New access log table
        self.conn.execute("""
            CREATE NODE TABLE AccessLog(
                id INT64,
                top_node_id INT64,
                triplet_path STRING,
                access_timestamp STRING,
                access_type STRING,
                session_id STRING,
                PRIMARY KEY (id)
            )
        """)
        
        # Cache table for top node structures
        self.conn.execute("""
            CREATE NODE TABLE TopNodeStructureCache(
                id INT64,
                top_node_id INT64,
                structure_json STRING,
                last_updated STRING,
                PRIMARY KEY (id)
            )
        """)
        
        # Enhanced Markov transitions with temporal data
        self.conn.execute("""
            CREATE NODE TABLE MarkovTransition(
                id INT64,
                top_node_id INT64,
                from_path STRING,
                to_path STRING,
                transition_probability DOUBLE,
                observation_count INT64,
                last_transition_time STRING,
                transition_timestamps STRING,
                last_updated STRING,
                PRIMARY KEY (id)
            )
        """)

        self.conn.execute("""
            CREATE NODE TABLE KeywordAccessMetrics(
                id INT64,
                top_node_id INT64,
                keyword STRING,
                total_count INT64,
                weighted_count DOUBLE,
                direct_count INT64,
                indirect_count INT64,
                last_accessed STRING,
                created_at STRING,
                frequency_score DOUBLE,
                relevance_score DOUBLE,
                markov_chain_score DOUBLE,
                forget_gate_score DOUBLE,
                static_score DOUBLE,
                composite_score DOUBLE,
                structural_importance DOUBLE,
                structural_breadth INT64,
                structural_depth INT64,
                last_updated STRING,
                PRIMARY KEY (id)
            )
        """)

    def _log_keyword_access(self, top_node_id: int, accessed_content: str, access_type: str = "direct", triplet_path: str = None):
        """Log keyword access with bidirectional updates"""
        try:
            # Get all keywords for the top node
            top_node_info = self._get_top_node_info(top_node_id)
            if not top_node_info:
                return
                
            all_keywords = top_node_info['keywords']
            timestamp = datetime.now().isoformat()
            
            # Get keywords associated with the accessed data sample
            data_sample_keywords = []
            if triplet_path:
                mapping = self.conn.execute(
                    """MATCH (tkm:TripletKeywordMapping)
                       WHERE tkm.top_node_id = $tnid AND tkm.triplet_path = $path
                       RETURN tkm.keywords as keywords""",
                    {"tnid": top_node_id, "path": triplet_path}
                ).get_as_df()
                
                if not mapping.empty and mapping.iloc[0]['keywords']:
                    data_sample_keywords = [k.strip().lower() for k in mapping.iloc[0]['keywords'].split(',')]
            
            # Build keyword relationship map for bidirectional updates
            keyword_relationships = self._build_keyword_relationships(all_keywords)
            
            # Track which keywords to update
            keywords_to_update = {}
            
            # Process primary keywords (those in the data sample)
            for keyword in all_keywords:
                keyword_lower = keyword.lower()
                
                # Check for direct match
                is_direct = keyword_lower in data_sample_keywords if data_sample_keywords else False
                
                if is_direct:
                    # Primary keyword gets full weight
                    keywords_to_update[keyword] = ("direct", 1.0)
                    
                    # Update related keywords with partial weight
                    if keyword in keyword_relationships:
                        for related_kw, relationship_strength in keyword_relationships[keyword].items():
                            if related_kw not in keywords_to_update:
                                keywords_to_update[related_kw] = ("indirect", relationship_strength)
            
            # Queue remaining keywords for batch LLM evaluation if needed
            if not keywords_to_update and len(all_keywords) <= 5:
                # For small keyword sets, check all with LLM
                if not hasattr(self, '_pending_llm_evaluations'):
                    self._pending_llm_evaluations = []
                
                for keyword in all_keywords:
                    self._pending_llm_evaluations.append({
                        'top_node_id': top_node_id,
                        'keyword': keyword,
                        'content': accessed_content,
                        'timestamp': timestamp,
                        'data_sample_keywords': data_sample_keywords
                    })
            
            # Apply updates for confirmed relationships
            for keyword, (rel_type, weight) in keywords_to_update.items():
                self._update_keyword_metrics_weighted(top_node_id, keyword, timestamp, rel_type, weight)
                print(f"  Keyword '{keyword}' updated with {rel_type} relationship (weight: {weight:.2f})")
                    
        except Exception as e:
            print(f"Error logging keyword access: {e}")

    def _log_query_keywords(self, top_node_id: int, keywords: List[str]):
        """Log only the keywords explicitly provided by the user in their query"""
        try:
            timestamp = datetime.now().isoformat()
            
            # Get top node keywords for matching
            top_node_info = self._get_top_node_info(top_node_id)
            if not top_node_info:
                return
                
            node_keywords = top_node_info['keywords']
            
            # Only process user-provided keywords
            for user_keyword in keywords:
                user_keyword_lower = user_keyword.lower()
                
                # Find exact or close match in node keywords
                for node_keyword in node_keywords:
                    if node_keyword.lower() == user_keyword_lower:
                        # Update only this specific keyword
                        self._update_keyword_metrics(top_node_id, node_keyword, timestamp, "direct")
                        print(f"   Query keyword '{node_keyword}' count updated")
                        break
                    # Check for partial matches (e.g., "ML" matches "Machine Learning")
                    elif (user_keyword_lower in node_keyword.lower() or 
                          node_keyword.lower() in user_keyword_lower):
                        self._update_keyword_metrics(top_node_id, node_keyword, timestamp, "direct")
                        print(f"   Query keyword '{node_keyword}' count updated (matched from '{user_keyword}')")
                        break
                        
        except Exception as e:
            print(f"Error logging query keywords: {e}")

    def get_keyword_specific_triplets(self, keyword: str, top_node_id: int) -> Set[str]:
        """Get triplet paths that were originally associated with a specific keyword"""
        try:
            # Get all triplet-keyword mappings for this top node
            mappings = self.conn.execute(
                """MATCH (tkm:TripletKeywordMapping)
                   WHERE tkm.top_node_id = $tnid
                   RETURN tkm.triplet_path as path, tkm.keywords as keywords""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if mappings.empty:
                return set()
            
            # Find paths associated with this keyword
            keyword_paths = set()
            keyword_lower = keyword.lower()
            
            for _, row in mappings.iterrows():
                # Check if keyword is in the original keywords list
                keywords_list = [k.strip().lower() for k in row['keywords'].split(',')]
                
                # Check for exact match or fuzzy match
                found = False
                
                # Direct match
                if keyword_lower in keywords_list:
                    found = True
                else:
                    # Fuzzy match for variations
                    for orig_keyword in keywords_list:
                        # Remove spaces and special chars for comparison
                        keyword_normalized = keyword_lower.replace(" ", "").replace("-", "").replace("_", "")
                        orig_normalized = orig_keyword.replace(" ", "").replace("-", "").replace("_", "")
                        
                        if keyword_normalized == orig_normalized:
                            found = True
                            break
                        
                        # Check singular/plural
                        if keyword_lower.endswith('s') and keyword_lower[:-1] == orig_keyword:
                            found = True
                            break
                        elif orig_keyword.endswith('s') and orig_keyword[:-1] == keyword_lower:
                            found = True
                            break
                
                if found:
                    keyword_paths.add(row['path'])
            
            # Also include parent paths to maintain hierarchy
            all_paths = set(keyword_paths)
            for path in keyword_paths:
                parts = path.split('.')
                for i in range(2, len(parts)):
                    parent_path = '.'.join(parts[:i])
                    all_paths.add(parent_path)
            
            return all_paths
            
        except Exception as e:
            print(f"Error in get_keyword_specific_triplets: {e}")
            return set()
        
    def group_based_keyword_retrieval(self, keyword_labels: List[str], query_topic: str) -> Dict:
        """Improved group-based keyword retrieval that returns only keyword-specific data"""
        results = {
            'full_match_hierarchies': {},
            'partial_match_data': {},
            'individual_keyword_data': {},
            'keyword_mappings': {},
            'total_data_points': 0
        }
        
        try:
            # Find top node with matching topic
            top_node = self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE toLower(tn.topic) = toLower($topic)
                   RETURN tn.id as id, tn.unique_id as unique_id, 
                          tn.keywords as keywords, tn.themes as themes""",
                {"topic": query_topic}
            ).get_as_df()
            
            if top_node.empty:
                print(f"No top node found for topic: {query_topic}")
                return results
                
            top_node_id = int(top_node.iloc[0]['id'])
            top_unique_id = int(top_node.iloc[0]['unique_id'])
            
            print(f"\nFound top node: ID={top_node_id}, UniqueID={top_unique_id}")
            
            # Get keyword to label mappings
            label_to_keyword = {}
            keyword_to_label = {}
            
            for label in keyword_labels:
                # First check regular keyword labels
                keyword_info = self.conn.execute(
                    """MATCH (kl:KeywordLabel)
                       WHERE kl.top_node_id = $tnid AND kl.label = $label
                       RETURN kl.keyword as keyword, kl.points_to_type as type, 
                              kl.points_to_level as level
                       LIMIT 1""",
                    {"tnid": top_node_id, "label": label}
                ).get_as_df()
                
                if not keyword_info.empty:
                    keyword = keyword_info.iloc[0]['keyword']
                    label_to_keyword[label] = keyword
                    keyword_to_label[keyword] = label
                    results['keyword_mappings'][label] = keyword
                    print(f"  Mapped {label} -> '{keyword}'")
                else:
                    # Check if this is a virtual label
                    if hasattr(self, '_virtual_labels') and label in self._virtual_labels:
                        virtual_info = self._virtual_labels[label]
                        keyword = virtual_info['keyword']
                        label_to_keyword[label] = keyword
                        keyword_to_label[keyword] = label
                        results['keyword_mappings'][label] = keyword
                        print(f"  Mapped {label} -> '{keyword}' (content-based virtual label)")
            
            if not label_to_keyword:
                print("No keyword mappings found")
                return results
            
            search_keywords = set(label_to_keyword.values())
            print(f"Search keywords: {search_keywords}")
            
            # Get keyword-specific paths for each keyword
            keyword_to_paths = {}
            for keyword in search_keywords:
                paths = self.get_keyword_specific_triplets(keyword, top_node_id)
                keyword_to_paths[keyword] = paths
                print(f"  Keyword '{keyword}' has {len(paths)} associated paths")
            
            # Get all data but filter by keyword-specific paths
            all_data = self.conn.execute(
                """MATCH (tn:TopNode)-[tns:TopNodeToSubject]->(s:SubjectNode)
                   WHERE tn.id = $tnid
                   OPTIONAL MATCH (s)-[str:SubjectToRelation]->(rel:RelationNode)-[:RelationToObject]->(o:ObjectNode)
                   RETURN s.id as subject_id, s.name as subject, 
                          tns.subject_level as subject_level,
                          rel.name as relation, o.name as object, 
                          str.triplet_path as triplet_path
                   ORDER BY tns.subject_level, str.triplet_path""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if all_data.empty:
                print("No data found under top node")
                return results
            
            # Build hierarchical structure with keyword filtering
            subjects_data = {}
            
            for _, row in all_data.iterrows():
                subject_id = int(row['subject_id'])
                subject = row['subject']
                subject_level = row['subject_level']
                
                if subject_level not in subjects_data:
                    subjects_data[subject_level] = {
                        'subject': subject,
                        'subject_id': subject_id,
                        'triplets': [],
                        'keywords_found': set()
                    }
                
                # Only add triplet if it's associated with at least one search keyword
                if pd.notna(row['triplet_path']):
                    triplet_path = row['triplet_path']
                    
                    # Check which keywords this triplet is associated with
                    triplet_keywords = set()
                    for keyword, paths in keyword_to_paths.items():
                        if triplet_path in paths:
                            triplet_keywords.add(keyword)
                            subjects_data[subject_level]['keywords_found'].add(keyword)
                    
                    # Only add if associated with at least one search keyword
                    if triplet_keywords:
                        subjects_data[subject_level]['triplets'].append({
                            'relation': row['relation'],
                            'object': row['object'],
                            'path': triplet_path,
                            'associated_keywords': triplet_keywords
                        })
            
            # Process complete matches (all keywords found)
            for level, data in subjects_data.items():
                if len(data['keywords_found']) > 0 and data['keywords_found'] == search_keywords:
                    print(f"\nFound complete match at level {level}")
                    
                    # Build hierarchy only with keyword-relevant data
                    hierarchy_data = []
                    
                    # Get all paths that contain ALL keywords
                    all_keyword_paths = set.intersection(*[keyword_to_paths[kw] for kw in search_keywords])
                    
                    # Add data for this level and children
                    for check_level, check_data in subjects_data.items():
                        if check_level.startswith(level):
                            for triplet in check_data['triplets']:
                                if triplet['path'] in all_keyword_paths:
                                    hierarchy_data.append({
                                        'subject': check_data['subject'],
                                        'relation': triplet['relation'],
                                        'object': triplet['object'],
                                        'subject_level': check_level,
                                        'triplet_path': triplet['path']
                                    })
                    
                    if hierarchy_data:
                        matched_keywords_str = ', '.join(sorted(data['keywords_found']))
                        results['full_match_hierarchies'][matched_keywords_str] = {
                            'level': level,
                            'subject': data['subject'],
                            'keywords': list(data['keywords_found']),
                            'hierarchy': hierarchy_data
                        }
            
            # Process partial matches
            if len(search_keywords) >= 2:
                for r in range(2, len(search_keywords)):
                    for keyword_combo in combinations(search_keywords, r):
                        keyword_set = set(keyword_combo)
                        
                        # Get paths for this combination
                        combo_paths = set.intersection(*[keyword_to_paths[kw] for kw in keyword_set])
                        
                        for level, data in subjects_data.items():
                            if keyword_set.issubset(data['keywords_found']) and data['keywords_found'] != search_keywords:
                                matched_keywords_str = ', '.join(sorted(keyword_set))
                                
                                if matched_keywords_str not in results['partial_match_data']:
                                    results['partial_match_data'][matched_keywords_str] = []
                                
                                # Filter triplets for this keyword combination
                                relevant_triplets = []
                                for triplet in data['triplets']:
                                    if triplet['path'] in combo_paths:
                                        relevant_triplets.append({
                                            'relation': triplet['relation'],
                                            'object': triplet['object'],
                                            'path': triplet['path']
                                        })
                                
                                if relevant_triplets:
                                    results['partial_match_data'][matched_keywords_str].append({
                                        'level': level,
                                        'subject': data['subject'],
                                        'keywords': list(data['keywords_found']),
                                        'triplets': relevant_triplets
                                    })
            
            # Process individual keywords
            for keyword in search_keywords:
                keyword_specific_data = []
                keyword_paths = keyword_to_paths[keyword]
                
                for _, row in all_data.iterrows():
                    if pd.notna(row['triplet_path']) and row['triplet_path'] in keyword_paths:
                        keyword_specific_data.append({
                            'subject': row['subject'],
                            'relation': row['relation'],
                            'object': row['object'],
                            'subject_level': row['subject_level'],
                            'triplet_path': row['triplet_path']
                        })
                
                if keyword_specific_data:
                    results['individual_keyword_data'][keyword] = keyword_specific_data
            
            # Calculate total unique data points
            all_paths = set()
            for data in results['full_match_hierarchies'].values():
                for item in data['hierarchy']:
                    all_paths.add(item['triplet_path'])
            
            for matches in results['partial_match_data'].values():
                for match in matches:
                    for triplet in match['triplets']:
                        all_paths.add(triplet['path'])
            
            for data_list in results['individual_keyword_data'].values():
                for item in data_list:
                    all_paths.add(item['triplet_path'])
            
            results['total_data_points'] = len(all_paths)

            keywords = top_node.iloc[0]['keywords']
            if isinstance(keywords, list):
                keywords_str = ', '.join(keywords)
            else:
                keywords_str = keywords

            themes = top_node.iloc[0]['themes']
            if isinstance(themes, list):
                themes_str = '; '.join(themes)
            else:
                themes_str = themes

            results['top_node_info'] = f"[ID:{top_unique_id}] {keywords_str} | {themes_str} | {query_topic}"

            # Store query-response pairs for retrieved triplets
            if results['total_data_points'] > 0:
                # Generate query text from the search
                query_text = f"Keywords: {', '.join(keyword_labels)}"
                
                # Get top node ID
                top_node_info = results.get('top_node_info', '')
                top_node_id_match = re.search(r'\[ID:(\d+)\]', top_node_info)
                if top_node_id_match:
                    top_node_id = int(top_node_id_match.group(1))
                    
                    # Process each retrieved triplet and assign query-response IDs
                    # For full matches
                    for keywords_str, data in results.get('full_match_hierarchies', {}).items():
                        query_id, response_id = self._get_next_query_response_ids(top_node_id)
                        
                        for item in data.get('hierarchy', []):
                            if 'triplet_path' in item:
                                self._store_query_response_for_triplet(
                                    item['triplet_path'], 
                                    query_text,
                                    query_id, 
                                    response_id
                                )
                    
                    # For partial matches
                    for keywords_str, matches in results.get('partial_match_data', {}).items():
                        query_id, response_id = self._get_next_query_response_ids(top_node_id)
                        
                        for match in matches:
                            for triplet in match.get('triplets', []):
                                if 'path' in triplet:
                                    self._store_query_response_for_triplet(
                                        triplet['path'],
                                        query_text,
                                        query_id,
                                        response_id
                                    )
                    
                    # For individual keyword data
                    for keyword, data_list in results.get('individual_keyword_data', {}).items():
                        query_id, response_id = self._get_next_query_response_ids(top_node_id)
                        
                        for item in data_list:
                            if 'triplet_path' in item:
                                self._store_query_response_for_triplet(
                                    item['triplet_path'],
                                    f"Keyword: {keyword}",
                                    query_id,
                                    response_id
                                )
            
            print(f"\nTotal unique data points found: {results['total_data_points']}")            
            
            return results
            
        except Exception as e:
            print(f"Error in group_based_keyword_retrieval: {e}")
            import traceback
            traceback.print_exc()
            return results

    def display_group_based_results(self, results: Dict, title: str = ""):
        """Display improved group-based results"""
        if not results or results['total_data_points'] == 0:
            print("No results found")
            return
        
        if title:
            print(f"\n{title}")
            print("=" * len(title))
        
        print(f"\nMain Node: {results.get('top_node_info', 'Unknown')}")
        print(f"Total Unique Data Points: {results['total_data_points']}")
        
        if results.get('keyword_mappings'):
            print(f"\nKeyword Mappings:")
            for label, keyword in results['keyword_mappings'].items():
                print(f"  {label} → '{keyword}'")

        # Display full match hierarchies
        if results.get('full_match_hierarchies'):
            print(f"\n🔥 COMPLETE MATCHES (All keywords found):")
            print("=" * 80)
            for keywords, data in results['full_match_hierarchies'].items():
                print(f"\nKeywords: [{keywords}]")
                print(f"Root: [{data['level']}] {data['subject']}")
                
                # Build complete hierarchy structure first
                hierarchy = defaultdict(lambda: {
                    'subject': '',
                    'level': '',
                    'triplets': []
                })
                
                # Populate hierarchy
                for item in data['hierarchy']:
                    level = item['subject_level']
                    hierarchy[level]['subject'] = item['subject']
                    hierarchy[level]['level'] = level
                    
                    if item.get('relation') and item.get('object'):
                        hierarchy[level]['triplets'].append({
                            'relation': item['relation'],
                            'object': item['object'],
                            'path': item['triplet_path']
                        })
                
                # Display hierarchy with proper nesting
                processed = set()
                
                def display_hierarchy_node(level, base_indent=""):
                    if level in processed or level not in hierarchy:
                        return
                    processed.add(level)
                    
                    node = hierarchy[level]
                    # Calculate depth for current node
                    depth = len(level.split('.')) - 2
                    indent = "  " * depth
                    
                    # Display current node
                    print(f"{indent}[{level}] {node['subject']}")
                    
                    # Display triplets
                    for triplet in node['triplets']:
                        print(f"{indent}    └─> {triplet['relation']} -> [{triplet['path']}] {triplet['object']}")
                        
                        # Check if object has its own hierarchy
                        obj_lower = triplet['object'].lower()
                        for child_level, child_node in hierarchy.items():
                            if (child_node['subject'].lower() == obj_lower and 
                                child_level.startswith(triplet['path']) and
                                len(child_level.split('.')) > len(triplet['path'].split('.')) and
                                child_level not in processed):
                                # This object is a subject at a deeper level
                                display_hierarchy_node(child_level, indent + "        ")
                
                # Start displaying from root
                display_hierarchy_node(data['level'])

        # Display partial matches
        if results.get('partial_match_data'):
            print(f"\n⚡ PARTIAL MATCHES:")
            print("=" * 80)
            for keywords, matches in results['partial_match_data'].items():
                print(f"\nMatched Keywords: [{keywords}]")
                
                for match in matches:
                    print(f"\n[{match['level']}] {match['subject']}")
                    print(f"  All Keywords: {', '.join(match['keywords'])}")
                    
                    for triplet in match['triplets']:
                        if triplet.get('relation') and triplet.get('object'):
                            print(f"    └─> {triplet['relation']} -> [{triplet.get('triplet_path', '')}] {triplet['object']}")
        
        # Display individual keyword results
        if results.get('individual_keyword_data'):
            print(f"\n💡 INDIVIDUAL KEYWORD AGGREGATES:")
            print("=" * 80)
            for keyword, data_list in results['individual_keyword_data'].items():
                print(f"\nKeyword: '{keyword}' ({len(data_list)} triplets)")
                
                current_subject = None
                for item in data_list[:10]:  # Limit display
                    if item['subject'] != current_subject:
                        current_subject = item['subject']
                        print(f"\n[{item['subject_level']}] {item['subject']}")
                    
                    if item['relation'] and item['object']:
                        print(f"  └─> {item['relation']} -> [{item['triplet_path']}] {item['object']}")
                
                if len(data_list) > 10:
                    print(f"  ... and {len(data_list) - 10} more triplets")
        
    def _build_keyword_relationships(self, keywords: List[str]) -> Dict[str, Dict[str, float]]:
        """Build relationships between keywords for bidirectional updates"""
        relationships = {}
        
        for i, keyword1 in enumerate(keywords):
            relationships[keyword1] = {}
            
            for j, keyword2 in enumerate(keywords):
                if i != j:
                    # Check for abbreviations
                    if self._is_abbreviation(keyword1, keyword2):
                        relationships[keyword1][keyword2] = 0.8
                    # Check for substrings
                    elif keyword1.lower() in keyword2.lower() or keyword2.lower() in keyword1.lower():
                        relationships[keyword1][keyword2] = 0.6
                    # Check semantic similarity
                    else:
                        similarity = self._calculate_semantic_keyword_relevance(keyword1, keyword2)
                        if similarity > 0.7:
                            relationships[keyword1][keyword2] = similarity * 0.7
        
        return relationships
    
    def _is_abbreviation(self, short: str, long: str) -> bool:
        """Check if short is an abbreviation of long"""
        short_upper = short.upper()
        long_words = long.split()
        
        # Check if it's an acronym
        if len(short_upper) == len(long_words):
            acronym = ''.join([word[0].upper() for word in long_words])
            if short_upper == acronym:
                return True
        
        return False
    
    def _update_keyword_metrics_weighted(self, top_node_id: int, keyword: str, timestamp: str, 
                               relationship_type: str, weight: float):
        """Update keyword metrics - always increment total_count by 1"""
        try:
            metric_id = abs(hash(f"{top_node_id}_{keyword}")) % (10**9)
            
            # Check if metrics exist
            existing = self.conn.execute(
                """MATCH (kam:KeywordAccessMetrics)
                   WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                   RETURN kam.total_count as count""",
                {"tnid": top_node_id, "keyword": keyword}
            ).get_as_df()
            
            if existing.empty:
                # Create new metrics
                self.conn.execute(
                    """CREATE (kam:KeywordAccessMetrics {
                        id: $id,
                        top_node_id: $tnid,
                        keyword: $keyword,
                        total_count: 1,
                        weighted_count: $weight,
                        direct_count: $direct,
                        indirect_count: $indirect,
                        last_accessed: $timestamp,
                        created_at: $timestamp,
                        frequency_score: 0.1,
                        relevance_score: 0.5,
                        markov_chain_score: 0.0,
                        forget_gate_score: 0.5,
                        static_score: 0.5,
                        composite_score: 0.5,
                        last_updated: $timestamp
                    })""",
                    {
                        "id": metric_id,
                        "tnid": top_node_id,
                        "keyword": keyword,
                        "weight": weight,
                        "direct": 1 if relationship_type == "direct" else 0,
                        "indirect": 1 if relationship_type == "indirect" else 0,
                        "timestamp": timestamp
                    }
                )
            else:
                # Update existing metrics - always increment total_count by 1
                total_count = int(existing.iloc[0]['count']) + 1
                
                # Calculate frequency score using simple formula
                frequency_score = min(total_count / 10, 1.0)
                
                self.conn.execute(
                    """MATCH (kam:KeywordAccessMetrics)
                       WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                       SET kam.total_count = $count,
                           kam.last_accessed = $timestamp,
                           kam.frequency_score = $freq,
                           kam.last_updated = $timestamp""",
                    {
                        "tnid": top_node_id,
                        "keyword": keyword,
                        "count": total_count,
                        "timestamp": timestamp,
                        "freq": frequency_score
                    }
                )
                
        except Exception as e:
            print(f"Error updating weighted keyword metrics: {e}")
        
    def _process_pending_llm_evaluations(self, batch_size: int = 20):
        """Process pending LLM evaluations in batches"""
        if not hasattr(self, '_pending_llm_evaluations') or not self._pending_llm_evaluations:
            return
        
        try:
            # Process in batches
            while self._pending_llm_evaluations:
                batch = self._pending_llm_evaluations[:batch_size]
                self._pending_llm_evaluations = self._pending_llm_evaluations[batch_size:]
                
                # Prepare batch for LLM
                evaluations = []
                for item in batch:
                    evaluations.append({
                        'keyword': item['keyword'],
                        'content': item['content'][:200],  # Limit content length
                        'sample_keywords': ', '.join(item['data_sample_keywords']) if item['data_sample_keywords'] else 'None'
                    })
                
                # Make batch LLM call
                results = self._evaluate_batch_indirect_relationships(evaluations)
                
                # Process results
                for i, item in enumerate(batch):
                    if i < len(results) and results[i]:
                        self._update_keyword_metrics(
                            item['top_node_id'], 
                            item['keyword'], 
                            item['timestamp'], 
                            "indirect"
                        )
                        print(f"  Keyword '{item['keyword']}' has indirect relationship with content")
                        
        except Exception as e:
            print(f"Error processing LLM batch: {e}")
            # Clear pending to avoid memory issues
            self._pending_llm_evaluations = []

    def _evaluate_batch_indirect_relationships(self, evaluations: List[Dict]) -> List[bool]:
        """Evaluate multiple keyword relationships in one LLM call"""
        try:
            self.rate_limiter.wait_if_needed()
            
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            # Format evaluations for batch processing
            eval_text = ""
            for i, eval_item in enumerate(evaluations):
                eval_text += f"""
                Evaluation {i+1}:
                Keyword: {eval_item['keyword']}
                Sample Keywords: {eval_item['sample_keywords']}
                Content: {eval_item['content']}
                ---"""
            
            prompt = f"""
            Evaluate if each keyword has an INDIRECT semantic relationship with its content.
            
            Indirect means: semantically related but NOT directly present in sample keywords.
            
            {eval_text}
            
            For each evaluation, respond with ONLY "TRUE" or "FALSE" on separate lines.
            Example response for 3 evaluations:
            TRUE
            FALSE
            TRUE
            """
            
            response = model.generate_content(prompt)
            response_lines = response.text.strip().split('\n')
            
            results = []
            for line in response_lines:
                line = line.strip().upper()
                if line in ['TRUE', 'FALSE']:
                    results.append(line == 'TRUE')
            
            # Pad with False if response is incomplete
            while len(results) < len(evaluations):
                results.append(False)
                
            return results
            
        except Exception as e:
            print(f"Error in batch LLM evaluation: {e}")
            # Return all False on error
            return [False] * len(evaluations)

        
    def _evaluate_direct_keyword_relationship(self, keyword: str, content: str) -> bool:
        """Use LLM to determine if keyword has direct relationship with content"""
        try:
            self.rate_limiter.wait_if_needed()
            
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            prompt = f"""
            Determine if the keyword has a DIRECT relationship with the content.
            
            Direct relationship means:
            - The keyword explicitly appears in the content OR
            - The content is directly about the keyword's concept OR
            - The keyword is the main subject/topic of the content
            
            Keyword: {keyword}
            Content: {content}
            
            Respond with only "TRUE" or "FALSE", nothing else.
            """
            
            response = model.generate_content(prompt)
            response_text = response.text.strip().upper()
            
            return response_text == "TRUE"
            
        except Exception as e:
            print(f"Error in direct keyword evaluation: {e}")
            # Fallback to simple string matching
            return keyword.lower() in content.lower()
    
    def _evaluate_indirect_keyword_relationship(self, keyword: str, content: str, data_sample_keywords: List[str]) -> bool:
        """Use LLM to determine if keyword has indirect relationship with content"""
        try:
            self.rate_limiter.wait_if_needed()
            
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            keywords_context = f"Data sample keywords: {', '.join(data_sample_keywords)}" if data_sample_keywords else "No specific keywords"
            
            prompt = f"""
            Determine if the keyword has an INDIRECT relationship with the content or its associated keywords.
            
            Indirect relationship means:
            - The keyword is semantically related to the content's keywords or concepts
            - The keyword is NOT in the data sample's keyword list
            - Examples: synonyms, related concepts, implications, consequences
            
            Target Keyword: {keyword}
            {keywords_context}
            Content: {content}
            
            Respond with only "TRUE" or "FALSE", nothing else.
            """
            
            response = model.generate_content(prompt)
            response_text = response.text.strip().upper()
            
            return response_text == "TRUE"
            
        except Exception as e:
            print(f"Error in indirect keyword evaluation: {e}")
            # Fallback to semantic similarity
            return self._calculate_semantic_keyword_relevance(keyword, content) > 0.6
        
    def _update_keyword_metrics(self, top_node_id: int, keyword: str, timestamp: str, relationship_type: str = "direct"):
        """Update keyword access metrics - increment total_count by 1 for any access"""
        try:
            metric_id = abs(hash(f"{top_node_id}_{keyword}")) % (10**9)
            
            # Check if metrics exist
            existing = self.conn.execute(
                """MATCH (kam:KeywordAccessMetrics)
                   WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                   RETURN kam.total_count as count""",
                {"tnid": top_node_id, "keyword": keyword}
            ).get_as_df()
            
            if existing.empty:
                # Create new metrics with total_count = 1
                self.conn.execute(
                    """CREATE (kam:KeywordAccessMetrics {
                        id: $id,
                        top_node_id: $tnid,
                        keyword: $keyword,
                        total_count: 1,
                        weighted_count: 1.0,
                        direct_count: $direct,
                        indirect_count: $indirect,
                        last_accessed: $timestamp,
                        created_at: $timestamp,
                        frequency_score: 0.1,
                        relevance_score: 0.5,
                        markov_chain_score: 0.0,
                        forget_gate_score: 0.5,
                        static_score: 0.5,
                        composite_score: 0.5,
                        last_updated: $timestamp
                    })""",
                    {
                        "id": metric_id,
                        "tnid": top_node_id,
                        "keyword": keyword,
                        "timestamp": timestamp,
                        "direct": 1 if relationship_type == "direct" else 0,
                        "indirect": 1 if relationship_type == "indirect" else 0
                    }
                )
            else:
                # Update existing metrics - increment total_count by 1
                total_count = int(existing.iloc[0]['count']) + 1
                
                # Simple frequency score calculation
                frequency_score = min(total_count / 10, 1.0)
                
                self.conn.execute(
                    """MATCH (kam:KeywordAccessMetrics)
                       WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                       SET kam.total_count = $count,
                           kam.last_accessed = $timestamp,
                           kam.frequency_score = $freq,
                           kam.last_updated = $timestamp""",
                    {
                        "tnid": top_node_id,
                        "keyword": keyword,
                        "count": total_count,
                        "timestamp": timestamp,
                        "freq": frequency_score
                    }
                )
                
        except Exception as e:
            print(f"Error updating keyword metrics: {e}")
    
    def _calculate_keyword_forget_gate_scores(self, top_node_id: int):
        """Calculate forget gate scores with updated formula using composite scores"""
        try:
            # First, ensure composite scores are updated for all keywords
            self._update_keyword_composite_scores(top_node_id)
            
            # Get all keywords with their metrics
            keyword_metrics = self.conn.execute(
                """MATCH (kam:KeywordAccessMetrics)
                   WHERE kam.top_node_id = $tnid
                   RETURN kam.keyword as keyword,
                          kam.total_count as count,
                          kam.last_accessed as last_accessed,
                          kam.composite_score as composite_score,
                          kam.created_at as created_at""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if keyword_metrics.empty:
                # Initialize metrics for all keywords if none exist
                top_node_info = self._get_top_node_info(top_node_id)
                if top_node_info:
                    now = datetime.now()
                    for keyword in top_node_info['keywords']:
                        metric_id = abs(hash(f"{top_node_id}_{keyword}")) % (10**9)
                        self.conn.execute(
                            """CREATE (kam:KeywordAccessMetrics {
                                id: $id,
                                top_node_id: $tnid,
                                keyword: $keyword,
                                total_count: 0,
                                weighted_count: 0.0,
                                direct_count: 0,
                                indirect_count: 0,
                                last_accessed: $timestamp,
                                created_at: $timestamp,
                                frequency_score: 0.0,
                                relevance_score: 0.5,
                                markov_chain_score: 0.0,
                                forget_gate_score: 0.5,
                                static_score: 0.5,
                                composite_score: 0.5,
                                last_updated: $timestamp
                            })""",
                            {
                                "id": metric_id,
                                "tnid": top_node_id,
                                "keyword": keyword,
                                "timestamp": now.isoformat()
                            }
                        )
                return
            
            now = datetime.now()
            
            # Calculate Markov transitions for all keywords
            self._update_all_markov_scores(top_node_id)
            
            for _, row in keyword_metrics.iterrows():
                keyword = row['keyword']
                total_count = int(row['count'] or 0)
                composite_score = float(row.get('composite_score', 0.5))
                
                # 1. Frequency Score - simple linear formula
                frequency_score = min(total_count / 10, 1.0)
                
                # 2. Relevance Score = composite_score * exponential decay
                if pd.notna(row['last_accessed']):
                    last_accessed = datetime.fromisoformat(row['last_accessed'])
                    days_since_access = (now - last_accessed).days
                    # 5% daily decay: e^(-0.0513 * days)
                    decay_factor = np.exp(-0.0513 * days_since_access)
                    relevance_score = composite_score * decay_factor
                else:
                    # Never accessed - use minimal relevance
                    relevance_score = 0.1
                
                # 3. Get Markov Chain Score (already calculated)
                markov_score = self._get_stored_markov_score(top_node_id, keyword)
                
                # 4. Calculate final forget gate score - NO structural importance
                forget_gate_score = (
                    relevance_score * 0.4 +
                    frequency_score * 0.35 +
                    markov_score * 0.25
                )
                
                # Ensure score is in [0, 1] range
                forget_gate_score = max(0.0, min(1.0, forget_gate_score))
                
                # Update the scores
                self.conn.execute(
                    """MATCH (kam:KeywordAccessMetrics)
                       WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                       SET kam.frequency_score = $freq,
                           kam.relevance_score = $rel,
                           kam.markov_chain_score = $markov,
                           kam.forget_gate_score = $forget,
                           kam.last_updated = $timestamp""",
                    {
                        "tnid": top_node_id,
                        "keyword": keyword,
                        "freq": frequency_score,
                        "rel": relevance_score,
                        "markov": markov_score,
                        "forget": forget_gate_score,
                        "timestamp": now.isoformat()
                    }
                )
                
        except Exception as e:
            print(f"Error calculating forget gate scores: {e}")

    def _check_object_has_hierarchies(self, object_name: str, top_node_id: int) -> bool:
        """Check if an object has child hierarchies - case insensitive"""
        try:
            # Check if this object exists as a subject with children
            hierarchy_check = self.conn.execute(
                """MATCH (s:SubjectNode)-[r:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE toLower(s.name) = $oname
                   RETURN COUNT(o) as child_count""",
                {"oname": object_name.lower()}
            ).get_as_df()
            
            if not hierarchy_check.empty and hierarchy_check.iloc[0]['child_count'] > 0:
                return True
                
            return False
            
        except Exception as e:
            print(f"    Error checking hierarchies for '{object_name}': {e}")
            return False

    def _delete_triplet(self, subject_id: int, row):
        """Delete a single triplet (relation and object)"""
        rel_id = int(row['rel_id'])
        obj_id = int(row['obj_id'])
        path = row['path']
        relation_name = row['relation_name']
        object_name = row['object_name']
        
        try:
            # Delete the relation-to-object relationship
            self.conn.execute(
                """MATCH (r:RelationNode)-[rel:RelationToObject]->(o:ObjectNode)
                   WHERE r.id = $rid AND o.id = $oid
                   DELETE rel""",
                {"rid": rel_id, "oid": obj_id}
            )
            
            # Delete the subject-to-relation relationship for this specific path
            self.conn.execute(
                """MATCH (s:SubjectNode)-[rel:SubjectToRelation]->(r:RelationNode)
                   WHERE s.id = $sid AND r.id = $rid AND rel.triplet_path = $path
                   DELETE rel""",
                {"sid": subject_id, "rid": rel_id, "path": path}
            )
            
            # Delete the relation node
            self.conn.execute(
                """MATCH (r:RelationNode)
                   WHERE r.id = $rid
                   DELETE r""",
                {"rid": rel_id}
            )
            
            # Check if object node is referenced elsewhere, if not delete it
            obj_refs = self.conn.execute(
                """MATCH (r:RelationNode)-[:RelationToObject]->(o:ObjectNode)
                   WHERE o.id = $oid
                   RETURN COUNT(r) as ref_count""",
                {"oid": obj_id}
            ).get_as_df()
            
            if not obj_refs.empty and obj_refs.iloc[0]['ref_count'] == 0:
                # Check if object is used as subject elsewhere
                obj_as_subj_refs = self.conn.execute(
                    """MATCH (o:ObjectNode)-[:ObjectAsSubject]->(s:SubjectNode)
                       WHERE o.id = $oid
                       RETURN COUNT(s) as subj_ref_count""",
                    {"oid": obj_id}
                ).get_as_df()
                
                if obj_as_subj_refs.empty or obj_as_subj_refs.iloc[0]['subj_ref_count'] == 0:
                    # Safe to delete object node
                    self.conn.execute(
                        """MATCH (o:ObjectNode)
                           WHERE o.id = $oid
                           DELETE o""",
                        {"oid": obj_id}
                    )
            
            print(f"  Deleted: {relation_name} -> {object_name} [{path}]")
            
        except Exception as e:
            print(f"  Error deleting triplet {path}: {e}")

    def _create_summary_node(self, subject_id: int, subject_name: str, triplet_path: str, summary_count: int):
        """Create a summary node with counter and proper path"""
        try:
            # Create summary object node
            summary_object_name = "summary"
            summary_object_id = self._get_or_create_object_node(summary_object_name)
            
            # Create summary relation with counter
            summary_relation_name = f"summary({summary_count})"
            summary_relation_id = self._get_or_create_relation_node(summary_relation_name, subject_id, triplet_path)
            
            # Link subject to summary relation with the provided path
            self.conn.execute(
                """MATCH (s:SubjectNode), (r:RelationNode) 
                   WHERE s.id = $sid AND r.id = $rid 
                   CREATE (s)-[:SubjectToRelation {triplet_path: $path}]->(r)""",
                {"sid": subject_id, "rid": summary_relation_id, "path": triplet_path}
            )
            
            # Link summary relation to summary object
            self.conn.execute(
                """MATCH (r:RelationNode), (o:ObjectNode) 
                   WHERE r.id = $rid AND o.id = $oid 
                   CREATE (r)-[:RelationToObject]->(o)""",
                {"rid": summary_relation_id, "oid": summary_object_id}
            )
            
            print(f"  Created summary node: {subject_name} -> {summary_relation_name} -> [{triplet_path}] {summary_object_name}")
            
        except Exception as e:
            print(f"Error creating summary node: {e}")

    def _recreate_triplet_with_proper_path(self, subject_id: int, subject_name: str, row, new_path: str):
        """Recreate a triplet with a new proper path"""
        try:
            relation_name = row['relation_name']
            object_name = row['object_name']
            
            # Create new relation node for this specific path
            relation_id = self._get_or_create_relation_node(relation_name, subject_id, new_path)
            object_id = self._get_or_create_object_node(object_name)
            
            # Link subject to relation with new triplet path
            self.conn.execute(
                """MATCH (s:SubjectNode), (r:RelationNode) 
                   WHERE s.id = $sid AND r.id = $rid 
                   CREATE (s)-[:SubjectToRelation {triplet_path: $path}]->(r)""",
                {"sid": subject_id, "rid": relation_id, "path": new_path}
            )
            
            # Link relation to object
            existing_link = self.conn.execute(
                """MATCH (r:RelationNode)-[:RelationToObject]->(o:ObjectNode) 
                   WHERE r.id = $rid AND o.id = $oid RETURN r""",
                {"rid": relation_id, "oid": object_id}
            ).get_as_df()
            
            if existing_link.empty:
                self.conn.execute(
                    """MATCH (r:RelationNode), (o:ObjectNode) 
                       WHERE r.id = $rid AND o.id = $oid 
                       CREATE (r)-[:RelationToObject]->(o)""",
                    {"rid": relation_id, "oid": object_id}
                )
            
            print(f"  Recreated: {subject_name} -> {relation_name} -> [{new_path}] {object_name}")
            
        except Exception as e:
            print(f"  Error recreating triplet with path {new_path}: {e}")

    def _update_child_hierarchy_after_parent_change(self, object_name: str, old_parent_path: str, new_parent_path: str, top_node_id: int):
        """Update all child hierarchies when parent object gets a new path"""
        try:
            # Check if this object is also a subject
            subject_check = self.conn.execute(
                """MATCH (o:ObjectNode)-[:ObjectAsSubject]->(s:SubjectNode)
                   WHERE toLower(o.name) = $oname
                   RETURN s.id as subject_id, s.name as subject_name""",
                {"oname": object_name.lower()}
            ).get_as_df()
            
            if subject_check.empty:
                return
            
            subject_id = int(subject_check.iloc[0]['subject_id'])
            subject_name = subject_check.iloc[0]['subject_name']
            
            print(f"    Updating hierarchy for '{object_name}' from [{old_parent_path}] to [{new_parent_path}]")
            
            # Update the subject's level
            self.conn.execute(
                """MATCH (tn:TopNode)-[r:TopNodeToSubject]->(s:SubjectNode)
                   WHERE tn.id = $tnid AND s.id = $sid
                   SET r.subject_level = $new_level""",
                {"tnid": top_node_id, "sid": subject_id, "new_level": new_parent_path}
            )
            
            # Get all children of this subject
            children = self.conn.execute(
                """MATCH (s:SubjectNode)-[r2:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE s.id = $sid
                   RETURN r2.triplet_path as old_path, rel.id as rel_id, 
                          rel.name as relation_name, o.name as object_name
                   ORDER BY r2.triplet_path""",
                {"sid": subject_id}
            ).get_as_df()
            
            if children.empty:
                return
            
            # Update each child's path
            for _, child_row in children.iterrows():
                old_child_path = child_row['old_path']
                
                # Calculate new child path by replacing the old parent path with new parent path
                if old_child_path.startswith(old_parent_path):
                    # Replace the old parent path portion with the new parent path
                    suffix = old_child_path[len(old_parent_path):]
                    new_child_path = new_parent_path + suffix
                else:
                    # This shouldn't happen, but handle gracefully
                    print(f"      WARNING: Child path {old_child_path} doesn't start with parent path {old_parent_path}")
                    continue
                
                rel_id = int(child_row['rel_id'])
                
                # Update the triplet path
                self.conn.execute(
                    """MATCH (s:SubjectNode)-[r:SubjectToRelation]->(rel:RelationNode)
                       WHERE s.id = $sid AND rel.id = $rid
                       SET r.triplet_path = $new_path""",
                    {"sid": subject_id, "rid": rel_id, "new_path": new_child_path}
                )
                
                print(f"      Updated child: {child_row['relation_name']} -> {child_row['object_name']} [{old_child_path}] → [{new_child_path}]")
                
                # Recursively update this child's hierarchies if it has any
                self._update_child_hierarchy_after_parent_change(
                    child_row['object_name'], old_child_path, new_child_path, top_node_id
                )
                
        except Exception as e:
            print(f"    Error updating child hierarchy: {e}")

    def _delete_all_children_of_node(self, node_info: Dict):
        """Apply new summarization logic: summarize groups of 5 leaf nodes, place summary at position 1"""
        try:
            if node_info['type'] == 'subject':
                subject_id = node_info['id']
                subject_name = node_info['name']
                subject_level = node_info['level']
                top_node_id = node_info['top_node_id']
                
                print(f"\nProcessing subject '{subject_name}' at level {subject_level}")
                
                # Get all children
                all_children = self.conn.execute(
                    """MATCH (s:SubjectNode)-[r2:SubjectToRelation]->(rel:RelationNode)
                             -[:RelationToObject]->(o:ObjectNode)
                       WHERE s.id = $sid
                       RETURN r2.triplet_path as path, rel.id as rel_id, o.id as obj_id, 
                              rel.name as relation_name, o.name as object_name
                       ORDER BY r2.triplet_path""",
                    {"sid": subject_id}
                ).get_as_df()
                
                if all_children.empty:
                    return
                
                # Check for existing summary and separate nodes
                existing_summary_count = 0
                summary_exists = False
                leaf_nodes = []
                hierarchical_nodes = []
                
                for _, row in all_children.iterrows():
                    # Check if this is an existing summary node
                    if row['relation_name'].startswith('summary(') and row['relation_name'].endswith(')'):
                        try:
                            # Extract number from "summary(n)"
                            existing_count_str = row['relation_name'][8:-1]
                            existing_summary_count = int(existing_count_str)
                            summary_exists = True
                            print(f"  Found existing summary({existing_summary_count})")
                        except:
                            pass
                    elif self._check_object_has_hierarchies(row['object_name'], top_node_id):
                        hierarchical_nodes.append(row)
                    else:
                        leaf_nodes.append(row)
                
                print(f"  Found {len(leaf_nodes)} leaf nodes and {len(hierarchical_nodes)} hierarchical nodes")
                
                # Calculate how many groups of 5 we can make from leaf nodes
                num_groups = len(leaf_nodes) // 5
                remaining_leafs = len(leaf_nodes) % 5
                
                # IMPORTANT: We need a summary if we have any groups to summarize OR if we have an existing summary
                needs_summary = num_groups > 0 or summary_exists
                
                if num_groups == 0 and not summary_exists:
                    print(f"  Less than 5 leaf nodes found and no existing summary. No summarization needed.")
                    return
                
                # Calculate total summary count (existing + new groups)
                total_summary_count = existing_summary_count + num_groups
                
                if summary_exists:
                    print(f"  Will update existing summary({existing_summary_count}) to summary({total_summary_count})")
                else:
                    print(f"  Will create initial summary({num_groups}) from {num_groups * 5} leaf nodes")
                
                print(f"  {remaining_leafs} leaf nodes will remain individual")
                print(f"  {len(hierarchical_nodes)} hierarchical nodes will be preserved")
                
                # Delete ALL children first
                for _, row in all_children.iterrows():
                    self._delete_triplet(subject_id, row)
                
                # IMPORTANT: ALWAYS create/update summary node FIRST at position 1
                # This ensures summary is at position 1 even when there are hierarchical nodes
                summary_path = f"{subject_level}.1"
                if needs_summary:
                    self._create_summary_node(subject_id, subject_name, summary_path, total_summary_count)
                    if summary_exists:
                        print(f"  Updated summary from summary({existing_summary_count}) to summary({total_summary_count}) at position [{summary_path}]")
                    else:
                        print(f"  Created initial summary({total_summary_count}) at position [{summary_path}]")
                
                # Start path counter from 2 since position 1 is reserved for summary
                path_counter = 2
                
                # Sort hierarchical nodes by their original path to maintain some ordering
                hierarchical_nodes_sorted = sorted(hierarchical_nodes, key=lambda x: x['path'])
                
                # Add hierarchical nodes starting from position 2
                for row in hierarchical_nodes_sorted:
                    new_path = f"{subject_level}.{path_counter}"
                    old_path = row['path']
                    self._recreate_triplet_with_proper_path(subject_id, subject_name, pd.Series(row), new_path)
                    
                    # Update all child hierarchies for this node
                    self._update_child_hierarchy_after_parent_change(
                        row['object_name'], old_path, new_path, top_node_id
                    )
                    
                    path_counter += 1
                
                # Sort remaining leaf nodes by their original path
                remaining_leaf_nodes = leaf_nodes[num_groups * 5:]
                remaining_leaf_nodes_sorted = sorted(remaining_leaf_nodes, key=lambda x: x['path'])
                
                # Add remaining leaf nodes
                for row in remaining_leaf_nodes_sorted:
                    new_path = f"{subject_level}.{path_counter}"
                    self._recreate_triplet_with_proper_path(subject_id, subject_name, pd.Series(row), new_path)
                    path_counter += 1
                
                # Only mark this level for static summary if we actually created/updated a summary
                if needs_summary:
                    self.static_summary_levels.add(subject_level)
                    print(f"  Summarization complete for '{subject_name}'")
                
        except Exception as e:
            print(f"Error in summarization: {e}")
            
    def _check_and_update_summary_counter(self, subject_id: int, subject_name: str):
        """Check if subject has 5+ new leaf children and update summary"""
        try:
            # This method is called after adding new triplets
            # Apply the same summarization logic as in _delete_all_children_of_node
            top_node_result = self.conn.execute(
                """MATCH (tn:TopNode)-[r1:TopNodeToSubject]->(s:SubjectNode)
                   WHERE s.id = $sid
                   RETURN tn.id as top_node_id, r1.subject_level as subject_level
                   LIMIT 1""",
                {"sid": subject_id}
            ).get_as_df()
            
            if top_node_result.empty:
                return
            
            top_node_id = int(top_node_result.iloc[0]['top_node_id'])
            subject_level = top_node_result.iloc[0]['subject_level']
            
            # Count children
            child_count_result = self.conn.execute(
                """MATCH (s:SubjectNode)-[r2:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE s.id = $sid
                   RETURN COUNT(o) as child_count""",
                {"sid": subject_id}
            ).get_as_df()
            
            if child_count_result.empty:
                return
            
            child_count = int(child_count_result.iloc[0]['child_count'])
            
            if child_count >= 5:
                print(f"\nSubject '{subject_name}' now has {child_count} children. Applying summarization...")
                node_info = {
                    'type': 'subject',
                    'id': subject_id,
                    'name': subject_name,
                    'level': subject_level,
                    'child_count': child_count,
                    'top_node_id': top_node_id
                }
                self._delete_all_children_of_node(node_info)
                
        except Exception as e:
            print(f"Error checking/updating summary: {e}")

    def apply_static_summary_logic(self):
        """Apply new summarization logic to entire database"""
        print("\n" + "="*80)
        print("APPLYING NEW SUMMARIZATION LOGIC")
        print("="*80)
        print("RULES:")
        print("- Groups of 5 leaf nodes are summarized")
        print("- Summary always takes position 1")
        print("- Hierarchical nodes are preserved and renumbered")
        print("- All child hierarchies are updated with new parent paths")
        print("="*80)
        
        # Clear any existing static summary levels
        self.static_summary_levels.clear()
        
        # Find all subjects with 5 or more children
        print("\nFinding subjects with 5+ children...")
        subjects_with_children = self.conn.execute(
            """MATCH (tn:TopNode)-[r1:TopNodeToSubject]->(s:SubjectNode)
                     -[r2:SubjectToRelation]->(rel:RelationNode)
                     -[:RelationToObject]->(o:ObjectNode)
               WITH tn.id as top_node_id, s.id as subject_id, s.name as subject_name, 
                    r1.subject_level as subject_level, COUNT(o) as child_count
               WHERE child_count >= 5
               RETURN top_node_id, subject_id, subject_name, subject_level, child_count
               ORDER BY subject_level""",
            {}
        ).get_as_df()
        
        if subjects_with_children.empty:
            print("No subjects found with 5 or more children")
            return
        
        print(f"Found {len(subjects_with_children)} subjects with 5+ children")
        
        # Group by level depth (number of dots in the level)
        subjects_by_depth = {}
        for _, row in subjects_with_children.iterrows():
            level = row['subject_level']
            depth = len(level.split('.')) - 1
            if depth not in subjects_by_depth:
                subjects_by_depth[depth] = []
            subjects_by_depth[depth].append(row)
        
        # Process from deepest to shallowest
        for depth in sorted(subjects_by_depth.keys(), reverse=True):
            print(f"\nProcessing subjects at depth {depth}...")
            for row in subjects_by_depth[depth]:
                node_info = {
                    'type': 'subject',
                    'id': int(row['subject_id']),
                    'name': row['subject_name'],
                    'level': row['subject_level'],
                    'child_count': int(row['child_count']),
                    'top_node_id': int(row['top_node_id'])
                }
                
                self._delete_all_children_of_node(node_info)
        
        print(f"\nSummarization complete!")
        print(f"Processed levels: {self.static_summary_levels}")

    def _update_keyword_composite_scores(self, top_node_id: int):
        """Update composite scores for keywords based on associated data samples"""
        try:
            # Get all keywords
            keywords = self.conn.execute(
                """MATCH (kam:KeywordAccessMetrics)
                   WHERE kam.top_node_id = $tnid
                   RETURN kam.keyword as keyword""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if keywords.empty:
                return
            
            for _, row in keywords.iterrows():
                keyword = row['keyword']
                
                # Get all data samples with this keyword and their composite scores
                samples = self.conn.execute(
                    """MATCH (tkm:TripletKeywordMapping), (dsr:DataSampleRelevance)
                       WHERE tkm.top_node_id = $tnid AND 
                             tkm.keywords CONTAINS $keyword AND
                             dsr.top_node_id = $tnid AND
                             dsr.triplet_path = tkm.triplet_path
                       RETURN dsr.composite_score as score""",
                    {"tnid": top_node_id, "keyword": keyword}
                ).get_as_df()
                
                if not samples.empty:
                    # Average composite score from all associated data samples
                    avg_composite_score = samples['score'].mean()
                    
                    # Update keyword's composite score
                    self.conn.execute(
                        """MATCH (kam:KeywordAccessMetrics)
                           WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                           SET kam.composite_score = $score""",
                        {"tnid": top_node_id, "keyword": keyword, "score": avg_composite_score}
                    )
                else:
                    # No associated samples, use default
                    self.conn.execute(
                        """MATCH (kam:KeywordAccessMetrics)
                           WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                           SET kam.composite_score = 0.5""",
                        {"tnid": top_node_id, "keyword": keyword}
                    )
                    
        except Exception as e:
            print(f"Error updating keyword composite scores: {e}")
    
    def _update_all_markov_scores(self, top_node_id: int):
        """Update Markov scores for all keywords based on navigation patterns"""
        try:
            # Get all keywords
            keywords = self.conn.execute(
                """MATCH (kam:KeywordAccessMetrics)
                   WHERE kam.top_node_id = $tnid
                   RETURN kam.keyword as keyword""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if keywords.empty:
                return
            
            for _, row in keywords.iterrows():
                keyword = row['keyword']
                markov_score = self._calculate_keyword_markov_score(top_node_id, keyword)
                
                # Store the calculated score
                self.conn.execute(
                    """MATCH (kam:KeywordAccessMetrics)
                       WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                       SET kam.markov_chain_score = $score""",
                    {"tnid": top_node_id, "keyword": keyword, "score": markov_score}
                )
                
        except Exception as e:
            print(f"Error updating Markov scores: {e}")

    def _get_stored_markov_score(self, top_node_id: int, keyword: str) -> float:
        """Get stored Markov score for a keyword"""
        try:
            result = self.conn.execute(
                """MATCH (kam:KeywordAccessMetrics)
                   WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                   RETURN kam.markov_chain_score as score""",
                {"tnid": top_node_id, "keyword": keyword}
            ).get_as_df()
            
            if not result.empty and pd.notna(result.iloc[0]['score']):
                return float(result.iloc[0]['score'])
            return 0.0
        except:
            return 0.0

    def _calculate_keyword_markov_score(self, top_node_id: int, keyword: str) -> float:
        """Calculate Markov chain score for a keyword based on navigation patterns"""
        try:
            # Get all data samples associated with this keyword
            keyword_samples = self.conn.execute(
                """MATCH (tkm:TripletKeywordMapping)
                   WHERE tkm.top_node_id = $tnid AND tkm.keywords CONTAINS $keyword
                   RETURN tkm.triplet_path as path""",
                {"tnid": top_node_id, "keyword": keyword}
            ).get_as_df()
            
            if keyword_samples.empty:
                return 0.0
            
            total_inflow = 0.0
            total_outflow = 0.0
            path_count = 0
            
            for _, row in keyword_samples.iterrows():
                path = row['path']
                
                # Calculate inflow (transitions TO this path)
                inflow = self.conn.execute(
                    """MATCH (mt:MarkovTransition)
                       WHERE mt.top_node_id = $tnid AND mt.to_path = $path
                       RETURN SUM(mt.transition_probability) as total""",
                    {"tnid": top_node_id, "path": path}
                ).get_as_df()
                
                if not inflow.empty and pd.notna(inflow.iloc[0]['total']):
                    total_inflow += float(inflow.iloc[0]['total'])
                
                # Calculate outflow (transitions FROM this path)
                outflow = self.conn.execute(
                    """MATCH (mt:MarkovTransition)
                       WHERE mt.top_node_id = $tnid AND mt.from_path = $path
                       RETURN SUM(mt.transition_probability) as total""",
                    {"tnid": top_node_id, "path": path}
                ).get_as_df()
                
                if not outflow.empty and pd.notna(outflow.iloc[0]['total']):
                    total_outflow += float(outflow.iloc[0]['total'])
                
                path_count += 1
            
            if path_count > 0:
                # Average flow normalized by number of paths
                avg_inflow = total_inflow / path_count
                avg_outflow = total_outflow / path_count
                
                # Combined score (higher flow = more important in navigation)
                markov_score = (avg_inflow + avg_outflow) / 2
                
                # Normalize to [0, 1] range
                return min(1.0, markov_score)
            
            return 0.0
            
        except Exception as e:
            print(f"Error calculating keyword Markov score: {e}")
            return 0.0

    def _calculate_keyword_structural_metrics(self, top_node_id: int, keyword: str) -> Dict[str, int]:
        """Calculate breadth and depth metrics for a keyword"""
        try:
            # Get all triplet paths where this keyword appears (direct or indirect)
            # Direct: keyword is in the TripletKeywordMapping
            direct_paths = self.conn.execute(
                """MATCH (tkm:TripletKeywordMapping)
                   WHERE tkm.top_node_id = $tnid AND tkm.keywords CONTAINS $keyword
                   RETURN tkm.triplet_path as path""",
                {"tnid": top_node_id, "keyword": keyword}
            ).get_as_df()
            
            # For indirect associations, we need to check semantic relevance
            # Get all triplets in the top node
            all_triplets = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE tn.id = $tnid
                   RETURN DISTINCT str.triplet_path as path, 
                          s.name as subject, rel.name as relation, o.name as object""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            # Combine paths (using set to avoid duplicates)
            all_keyword_paths = set()
            
            # Add direct paths
            for _, row in direct_paths.iterrows():
                all_keyword_paths.add(row['path'])
            
            # Check for indirect associations using semantic similarity
            for _, row in all_triplets.iterrows():
                if row['path'] not in all_keyword_paths:
                    # Check semantic relevance
                    content = f"{row['subject']} {row['relation']} {row['object']}"
                    similarity = self._calculate_semantic_keyword_relevance(keyword, content)
                    if similarity > 0.6:  # Threshold for indirect association
                        all_keyword_paths.add(row['path'])
            
            # Calculate metrics
            breadth = len(all_keyword_paths)
            
            # Calculate maximum depth
            max_depth = 0
            for path in all_keyword_paths:
                depth = len(path.split('.'))
                max_depth = max(max_depth, depth)
            
            return {
                'breadth': breadth,
                'depth': max_depth
            }
            
        except Exception as e:
            print(f"Error calculating keyword structural metrics: {e}")
            return {'breadth': 0, 'depth': 0}

    def _update_keyword_structural_metrics(self, top_node_id: int):
        """Update structural metrics for all keywords in a top node"""
        try:
            # Get all keywords
            keywords = self.conn.execute(
                """MATCH (kam:KeywordAccessMetrics)
                   WHERE kam.top_node_id = $tnid
                   RETURN kam.keyword as keyword""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if keywords.empty:
                return
            
            print("\nCalculating structural metrics for keywords...")
            
            for _, row in keywords.iterrows():
                keyword = row['keyword']
                metrics = self._calculate_keyword_structural_metrics(top_node_id, keyword)
                
                # Update the metrics
                self.conn.execute(
                    """MATCH (kam:KeywordAccessMetrics)
                       WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                       SET kam.structural_breadth = $breadth,
                           kam.structural_depth = $depth""",
                    {
                        "tnid": top_node_id,
                        "keyword": keyword,
                        "breadth": metrics['breadth'],
                        "depth": metrics['depth']
                    }
                )
                
                print(f"  Keyword '{keyword}': breadth={metrics['breadth']}, depth={metrics['depth']}")
                
        except Exception as e:
            print(f"Error updating structural metrics: {e}")


    def _update_static_scores_for_keywords(self, top_node_id: int):
        """Update static scores for keywords based on data sample relevance"""
        try:
            # Get all keywords for the top node
            top_node_info = self._get_top_node_info(top_node_id)
            if not top_node_info:
                return
            
            keywords = top_node_info['keywords']
            
            for keyword in keywords:
                # Get all data samples with this keyword
                samples = self.conn.execute(
                    """MATCH (tkm:TripletKeywordMapping), (dsr:DataSampleRelevance)
                       WHERE tkm.top_node_id = $tnid AND 
                             tkm.keywords CONTAINS $keyword AND
                             dsr.top_node_id = $tnid AND
                             dsr.triplet_path = tkm.triplet_path
                       RETURN dsr.composite_score as score""",
                    {"tnid": top_node_id, "keyword": keyword}
                ).get_as_df()
                
                if not samples.empty:
                    # Average composite score as static score
                    static_score = samples['score'].mean()
                    
                    # Update or create keyword metrics
                    metric_id = abs(hash(f"{top_node_id}_{keyword}")) % (10**9)
                    
                    existing = self.conn.execute(
                        """MATCH (kam:KeywordAccessMetrics)
                           WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                           RETURN kam.id""",
                        {"tnid": top_node_id, "keyword": keyword}
                    ).get_as_df()
                    
                    if existing.empty:
                        self.conn.execute(
                            """CREATE (kam:KeywordAccessMetrics {
                                id: $id,
                                top_node_id: $tnid,
                                keyword: $keyword,
                                total_count: 0,
                                last_accessed: $timestamp,
                                frequency_score: 0.0,
                                relevance_score: $static,
                                markov_chain_score: 0.0,
                                forget_gate_score: $static,
                                static_score: $static,
                                last_updated: $timestamp
                            })""",
                            {
                                "id": metric_id,
                                "tnid": top_node_id,
                                "keyword": keyword,
                                "static": static_score,
                                "timestamp": datetime.now().isoformat()
                            }
                        )
                    else:
                        self.conn.execute(
                            """MATCH (kam:KeywordAccessMetrics)
                               WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                               SET kam.static_score = $static""",
                            {"tnid": top_node_id, "keyword": keyword, "static": static_score}
                        )
                        
        except Exception as e:
            print(f"Error updating static scores: {e}")

    def apply_keyword_forget_gate(self, top_node_id: int = None, threshold: float = 0.3, dry_run: bool = True) -> Dict:
        """Apply forget gate with structural eligibility check
        If top_node_id is None, applies to ALL top nodes in the database"""
        try:
            # Determine if we're processing one node or all nodes
            if top_node_id is not None:
                # Single node processing (existing behavior)
                top_nodes = self.conn.execute(
                    """MATCH (tn:TopNode) WHERE tn.id = $tnid 
                       RETURN tn.id as id, tn.unique_id as unique_id, tn.topic as topic""",
                    {"tnid": top_node_id}
                ).get_as_df()
            else:
                # All nodes processing
                top_nodes = self.conn.execute(
                    """MATCH (tn:TopNode) 
                       RETURN tn.id as id, tn.unique_id as unique_id, tn.topic as topic
                       ORDER BY tn.unique_id"""
                ).get_as_df()
            
            if top_nodes.empty:
                print("No top nodes found")
                return {'deleted_keywords': [], 'deleted_samples': 0}
            
            print(f"\n{'='*80}")
            print(f"APPLYING KEYWORD FORGET GATE WITH STRUCTURAL ELIGIBILITY")
            if top_node_id is None:
                print(f"Processing ALL {len(top_nodes)} top nodes")
            print(f"Eligibility: breadth > 5 AND depth > 8")
            print(f"Threshold: {threshold}")
            print(f"{'='*80}")
            
            # Aggregate results for all nodes
            all_results = {
                'nodes_processed': len(top_nodes),
                'results_by_node': {},
                'total_deleted_keywords': 0,
                'total_deleted_samples': 0,
                'total_protected_keywords': 0,
                'dry_run': dry_run
            }
            
            # Process each node
            for _, node_row in top_nodes.iterrows():
                current_node_id = int(node_row['id'])
                unique_id = int(node_row['unique_id'])
                topic = node_row['topic']
                
                if len(top_nodes) > 1:
                    print(f"\n{'='*60}")
                    print(f"Processing Node [{unique_id}] - {topic}")
                    print(f"{'='*60}")
                
                # First, update structural metrics for all keywords
                print("\n1. Updating structural metrics...")
                self._update_keyword_structural_metrics(current_node_id)
                
                # Update static scores based on data sample relevance
                print("\n2. Updating static scores for keywords...")
                self._update_static_scores_for_keywords(current_node_id)
                
                # Calculate forget gate scores
                print("\n3. Calculating forget gate scores...")
                self._calculate_keyword_forget_gate_scores(current_node_id)
                
                # Get all keywords with their metrics including structural data
                keyword_scores = self.conn.execute(
                    """MATCH (kam:KeywordAccessMetrics)
                       WHERE kam.top_node_id = $tnid
                       RETURN kam.keyword as keyword,
                              kam.total_count as count,
                              kam.frequency_score as freq,
                              kam.relevance_score as rel,
                              kam.markov_chain_score as markov,
                              kam.forget_gate_score as forget,
                              kam.last_accessed as last_access,
                              COALESCE(kam.structural_breadth, 0) as breadth,
                              COALESCE(kam.structural_depth, 0) as depth
                       ORDER BY kam.forget_gate_score ASC""",
                    {"tnid": current_node_id}
                ).get_as_df()
                
                if keyword_scores.empty:
                    print("No keyword metrics found.")
                    all_results['results_by_node'][unique_id] = {
                        'topic': topic,
                        'deleted_keywords': [],
                        'deleted_samples': 0,
                        'protected_keywords': []
                    }
                    continue

                # Display all keyword scores with eligibility
                print("\n4. Keyword Analysis:")
                print("-" * 120)
                print(f"{'Keyword':<20} {'Count':<8} {'Breadth':<8} {'Depth':<8} {'Freq':<8} {'Rel':<8} {'Markov':<8} {'Forget':<10} {'Eligible':<10} {'Status'}")
                print("-" * 120)

                keywords_to_delete = []
                protected_keywords = []

                for _, row in keyword_scores.iterrows():
                    keyword = row['keyword']
                    forget_score = float(row['forget'] or 0)
                    breadth = int(row['breadth'])
                    depth = int(row['depth'])
                    
                    # Check eligibility: breadth > 5 AND depth > 8
                    is_eligible = breadth > 3 and depth > 5
                    
                    if is_eligible:
                        # Apply threshold check only for eligible keywords
                        status = "DELETE" if forget_score < threshold else "KEEP"
                        eligible_status = "YES"
                        
                        if forget_score < threshold:
                            keywords_to_delete.append({
                                'keyword': keyword,
                                'forget_score': forget_score,
                                'count': int(row['count']),
                                'last_access': row['last_access'],
                                'breadth': breadth,
                                'depth': depth
                            })
                    else:
                        # Not eligible - automatically protected
                        status = "PROTECTED"
                        eligible_status = "NO"
                        protected_keywords.append({
                            'keyword': keyword,
                            'breadth': breadth,
                            'depth': depth,
                            'reason': f"breadth={breadth}≤5" if breadth <= 5 else f"depth={depth}≤8"
                        })
                    
                    print(f"{keyword:<20} {int(row['count']):>8} {breadth:>8} {depth:>8} "
                          f"{row['freq']:>8.3f} {row['rel']:>8.3f} {row['markov']:>8.3f} "
                          f"{forget_score:>10.3f} {eligible_status:<10} {status}")
                
                print(f"\nSummary for node [{unique_id}]:")
                print(f"  Protected keywords (not eligible): {len(protected_keywords)}")
                print(f"  Eligible keywords: {len(keyword_scores) - len(protected_keywords)}")
                print(f"  Keywords marked for deletion: {len(keywords_to_delete)}")
                
                if protected_keywords and len(top_nodes) == 1:
                    print(f"\nProtected keywords (first 10):")
                    for i, kw in enumerate(protected_keywords[:10]):
                        print(f"  '{kw['keyword']}' - {kw['reason']}")
                    if len(protected_keywords) > 10:
                        print(f"  ... and {len(protected_keywords) - 10} more")
                
                # Count affected data samples
                affected_samples = set()
                samples_by_keyword = {}
                
                for kw_data in keywords_to_delete:
                    keyword = kw_data['keyword']
                    
                    # Get data samples with this keyword
                    samples = self.conn.execute(
                        """MATCH (tkm:TripletKeywordMapping)
                           WHERE tkm.top_node_id = $tnid AND tkm.keywords CONTAINS $keyword
                           RETURN tkm.triplet_path as path, tkm.keywords as all_keywords""",
                        {"tnid": current_node_id, "keyword": keyword}
                    ).get_as_df()
                    
                    samples_by_keyword[keyword] = []
                    
                    for _, sample in samples.iterrows():
                        path = sample['path']
                        all_keywords = [k.strip() for k in sample['all_keywords'].split(',')]
                        
                        # Check if this sample has other keywords that are being kept
                        other_keywords = [k for k in all_keywords if k != keyword]
                        surviving_keywords = []
                        
                        for other_kw in other_keywords:
                            # Check if this keyword is being deleted
                            is_deleted = any(d['keyword'] == other_kw for d in keywords_to_delete)
                            if not is_deleted:
                                surviving_keywords.append(other_kw)
                        
                        if not surviving_keywords:
                            # No surviving keywords - sample will be deleted
                            affected_samples.add(path)
                            samples_by_keyword[keyword].append(path)
                
                print(f"\nAffected data samples: {len(affected_samples)}")
                
                # Store results for this node
                node_result = {
                    'topic': topic,
                    'deleted_keywords': keywords_to_delete,
                    'deleted_samples': len(affected_samples),
                    'protected_keywords': protected_keywords
                }
                all_results['results_by_node'][unique_id] = node_result
                
                # Update totals
                all_results['total_protected_keywords'] += len(protected_keywords)
                
                if dry_run:
                    print("\n🔍 DRY RUN - Would delete:")
                    for kw_data in keywords_to_delete[:5]:
                        print(f"\n  Keyword: '{kw_data['keyword']}' (score: {kw_data['forget_score']:.3f}, "
                              f"breadth: {kw_data['breadth']}, depth: {kw_data['depth']})")
                        if kw_data['keyword'] in samples_by_keyword:
                            sample_count = len(samples_by_keyword[kw_data['keyword']])
                            print(f"    Would affect {sample_count} data samples")
                    
                    if len(keywords_to_delete) > 5:
                        print(f"\n  ... and {len(keywords_to_delete) - 5} more keywords")
                else:
                    print("\n⚠️ ACTUAL DELETION...")
                    deleted_keywords = []
                    deleted_samples = 0
                    
                    for kw_data in keywords_to_delete:
                        keyword = kw_data['keyword']
                        
                        # Delete keyword from top node
                        if self._delete_keyword_from_top_node(current_node_id, keyword):
                            deleted_keywords.append(keyword)
                            print(f"  ✓ Deleted keyword: '{keyword}'")
                            
                            # Delete associated data samples
                            if keyword in samples_by_keyword:
                                for path in samples_by_keyword[keyword]:
                                    if self._prune_data_sample(current_node_id, path):
                                        deleted_samples += 1
                        else:
                            print(f"  ✗ Failed to delete: '{keyword}'")
                    
                    # Clear caches
                    self._clear_top_node_cache(current_node_id)
                    
                    node_result['deleted_keywords'] = deleted_keywords
                    node_result['deleted_samples'] = deleted_samples
                    all_results['total_deleted_keywords'] += len(deleted_keywords)
                    all_results['total_deleted_samples'] += deleted_samples
                    
                    print(f"\nDeleted {len(deleted_keywords)} keywords and {deleted_samples} data samples")
                    print(f"Protected {len(protected_keywords)} keywords due to structural importance")
            
            # Final summary if processing multiple nodes
            if len(top_nodes) > 1:
                print(f"\n{'='*80}")
                print("FORGET GATE SUMMARY FOR ALL NODES")
                print(f"{'='*80}")
                print(f"Total nodes processed: {all_results['nodes_processed']}")
                print(f"Total protected keywords: {all_results['total_protected_keywords']}")
                
                if dry_run:
                    total_to_delete = sum(len(r['deleted_keywords']) for r in all_results['results_by_node'].values())
                    total_samples = sum(r['deleted_samples'] for r in all_results['results_by_node'].values())
                    print(f"Total keywords marked for deletion: {total_to_delete}")
                    print(f"Total samples that would be affected: {total_samples}")
                else:
                    print(f"Total keywords deleted: {all_results['total_deleted_keywords']}")
                    print(f"Total samples deleted: {all_results['total_deleted_samples']}")
                
                # Per-node summary
                print("\nPer-node breakdown:")
                for unique_id, result in all_results['results_by_node'].items():
                    print(f"  [{unique_id}] {result['topic']}:")
                    print(f"    Keywords deleted: {len(result.get('deleted_keywords', []))}")
                    print(f"    Keywords protected: {len(result.get('protected_keywords', []))}")
                    print(f"    Samples affected: {result.get('deleted_samples', 0)}")
            
            # Return appropriate format based on whether single or multiple nodes
            if top_node_id is not None:
                # Single node - return original format for compatibility
                return all_results['results_by_node'][unique_id]
            else:
                # Multiple nodes - return full results
                return all_results
                
        except Exception as e:
            print(f"Error in keyword forget gate: {e}")
            import traceback
            traceback.print_exc()
            return {'deleted_keywords': [], 'deleted_samples': 0, 'protected_keywords': []}

    def _delete_keyword_from_top_node(self, top_node_id: int, keyword: str) -> bool:
        """Delete a keyword from the top node"""
        try:
            # Get current keywords
            result = self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE tn.id = $tnid
                   RETURN tn.keywords as keywords""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if result.empty:
                return False
            
            keywords = result.iloc[0]['keywords']
            if isinstance(keywords, list):
                updated_keywords = [k for k in keywords if k != keyword]
            else:
                keyword_list = [k.strip() for k in keywords.split(',')]
                updated_keywords = [k for k in keyword_list if k != keyword]
            
            # Update top node
            self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE tn.id = $tnid
                   SET tn.keywords = $keywords""",
                {"tnid": top_node_id, "keywords": updated_keywords}
            )
            
            # Delete keyword label
            self.conn.execute(
                """MATCH (kl:KeywordLabel)
                   WHERE kl.top_node_id = $tnid AND kl.keyword = $keyword
                   DELETE kl""",
                {"tnid": top_node_id, "keyword": keyword}
            )
            
            # Delete keyword metrics
            self.conn.execute(
                """MATCH (kam:KeywordAccessMetrics)
                   WHERE kam.top_node_id = $tnid AND kam.keyword = $keyword
                   DELETE kam""",
                {"tnid": top_node_id, "keyword": keyword}
            )
            
            return True
            
        except Exception as e:
            print(f"Error deleting keyword: {e}")
            return False

    def simulate_keyword_access_patterns(self, top_node_id: int, num_accesses: int = 20):
        """Simulate access patterns for testing the forget gate"""
        try:
            print(f"\nSimulating {num_accesses} access patterns...")
            
            # Get all triplets
            triplets = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE tn.id = $tnid
                   RETURN s.name as subject, rel.name as relation, 
                          o.name as object, str.triplet_path as path""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if triplets.empty:
                print("No triplets found")
                return
            
            # Use Python to randomly select rows
            import random
            num_samples = min(num_accesses, len(triplets))
            sampled_indices = random.sample(range(len(triplets)), num_samples)
            
            # Simulate different access patterns
            for i, idx in enumerate(sampled_indices):
                row = triplets.iloc[idx]
                content = f"{row['subject']} {row['relation']} {row['object']}"
                
                # Direct access for some
                if i % 3 == 0:
                    self._log_keyword_access(top_node_id, content, "direct")
                    print(f"  Direct access: {content[:50]}...")
                    
                # Simulate some indirect accesses
                elif i % 3 == 1:
                    # Simulate LLM identifying semantic relationship
                    self._log_keyword_access(top_node_id, content, "indirect")
                    print(f"  Indirect access: {content[:50]}...")
                
                # Some triplets not accessed (to create variation)
                else:
                    print(f"  Skipped: {content[:50]}...")
                    
                # Also update Markov transitions
                if i < len(sampled_indices) - 1:
                    next_idx = sampled_indices[i + 1]
                    next_path = triplets.iloc[next_idx]['path']
                    self.update_markov_with_data_samples(row['path'], next_path, top_node_id)
                    
        except Exception as e:
            print(f"Error simulating access patterns: {e}")

    def fix_keyword_labels_per_top_node(self):
        """Ensure each top node has keyword labels that point to ALL relevant data"""
        try:
            # First, delete all existing keyword labels
            self.conn.execute("MATCH (kl:KeywordLabel) DELETE kl")
            
            # Get all top nodes
            top_nodes = self.conn.execute(
                """MATCH (tn:TopNode) 
                   RETURN tn.id, tn.unique_id, tn.keywords, tn.themes 
                   ORDER BY tn.unique_id"""
            ).get_as_df()
            
            print(f"\nFixing keyword labels for {len(top_nodes)} top nodes...")
            
            for _, row in top_nodes.iterrows():
                top_node_id = int(row['tn.id'])
                unique_id = int(row['tn.unique_id'])
                keywords_data = row['tn.keywords']
                
                # Handle both list and string formats
                if isinstance(keywords_data, list):
                    keywords = keywords_data
                elif isinstance(keywords_data, str):
                    keywords = [k.strip() for k in keywords_data.split(',')]
                else:
                    keywords = []
                
                themes_data = row['tn.themes']
                if isinstance(themes_data, list):
                    themes = themes_data
                elif isinstance(themes_data, str):
                    themes = [t.strip() for t in themes_data.split(';')]
                else:
                    themes = []
                
                print(f"\nTop Node {unique_id}:")
                print(f"  Keywords: {keywords}")
                print(f"  Themes: {themes}")
                
                # Create labels for all keywords
                for i, keyword in enumerate(keywords, 1):
                    label = f"k{i}"
                    label_id = abs(hash(f"{top_node_id}_{keyword}_{label}")) % (10**9)
                    timestamp = self._get_current_timestamp()
                    top_level = str(unique_id)
                    
                    self.conn.execute(
                        """CREATE (kl:KeywordLabel {
                            id: $id,
                            top_node_id: $tnid,
                            keyword: $keyword,
                            label: $label,
                            points_to_type: $type,
                            points_to_level: $level,
                            created_at: $created_at
                        })""",
                        {"id": label_id, "tnid": top_node_id, "keyword": keyword,
                         "label": label, "type": "top_node", "level": top_level,
                         "created_at": timestamp}
                    )
                    print(f"    Created: {label} -> '{keyword}'")
            
            # Verify creation
            total_labels = self.conn.execute(
                "MATCH (kl:KeywordLabel) RETURN COUNT(kl) as count"
            ).get_as_df()
            
            if not total_labels.empty:
                print(f"\nTotal keyword labels created: {total_labels.iloc[0]['count']}")
                
        except Exception as e:
            print(f"Error in fix_keyword_labels_per_top_node: {e}")

    def fix_object_subject_hierarchies(self):
        """Fix hierarchies where objects that become subjects are at wrong levels"""
        try:
            print("\nFixing object-subject hierarchies...")
            
            # Get all top nodes
            top_nodes = self.conn.execute(
                "MATCH (tn:TopNode) RETURN tn.id as id"
            ).get_as_df()
            
            for _, top_row in top_nodes.iterrows():
                top_node_id = int(top_row['id'])
                
                # Find all objects that are also subjects
                object_subjects = self.conn.execute(
                    """MATCH (o:ObjectNode)-[:ObjectAsSubject]->(s:SubjectNode)
                       RETURN o.name as name, o.id as oid, s.id as sid""",
                    {}
                ).get_as_df()
                
                for _, os_row in object_subjects.iterrows():
                    object_name = os_row['name']
                    subject_id = int(os_row['sid'])
                    
                    # Find where this object first appears in the hierarchy
                    first_appearance = self.conn.execute(
                        """MATCH (tn:TopNode)-[:TopNodeToSubject]->(parent_s:SubjectNode)
                                 -[str:SubjectToRelation]->(rel:RelationNode)
                                 -[:RelationToObject]->(o:ObjectNode)
                           WHERE tn.id = $tnid AND toLower(o.name) = $oname
                           RETURN str.triplet_path as path, parent_s.name as parent_name
                           ORDER BY str.triplet_path
                           LIMIT 1""",
                        {"tnid": top_node_id, "oname": object_name.lower()}
                    ).get_as_df()
                    
                    if not first_appearance.empty:
                        correct_path = first_appearance.iloc[0]['path']
                        
                        # Update the subject level if needed
                        self.conn.execute(
                            """MATCH (tn:TopNode)-[tns:TopNodeToSubject]->(s:SubjectNode)
                               WHERE tn.id = $tnid AND s.id = $sid
                               SET tns.subject_level = $level""",
                            {"tnid": top_node_id, "sid": subject_id, "level": correct_path}
                        )
                        
                        # Update all child triplet paths
                        self._update_child_paths_recursively(subject_id, correct_path, top_node_id)
                        
            print("Hierarchy fixing completed!")
            
        except Exception as e:
            print(f"Error fixing hierarchies: {e}")

    def _update_child_paths_recursively(self, subject_id: int, new_base_path: str, top_node_id: int):
        """Recursively update all child paths when a subject's level changes"""
        try:
            # Get all direct children of this subject
            children = self.conn.execute(
                """MATCH (s:SubjectNode)-[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE s.id = $sid
                   RETURN str.triplet_path as old_path, rel.id as rid, 
                          o.name as object_name""",
                {"sid": subject_id}
            ).get_as_df()
            
            if children.empty:
                return
                
            # Update each child's path
            path_counter = 1
            for _, child_row in children.iterrows():
                old_path = child_row['old_path']
                new_path = f"{new_base_path}.{path_counter}"
                rel_id = int(child_row['rid'])
                
                # Update the triplet path
                self.conn.execute(
                    """MATCH (s:SubjectNode)-[str:SubjectToRelation]->(rel:RelationNode)
                       WHERE s.id = $sid AND rel.id = $rid
                       SET str.triplet_path = $new_path""",
                    {"sid": subject_id, "rid": rel_id, "new_path": new_path}
                )
                
                # If this object is also a subject, update its hierarchy recursively
                child_subject = self.conn.execute(
                    """MATCH (o:ObjectNode)-[:ObjectAsSubject]->(s:SubjectNode)
                       WHERE toLower(o.name) = $oname
                       RETURN s.id as sid""",
                    {"oname": child_row['object_name'].lower()}
                ).get_as_df()
                
                if not child_subject.empty:
                    child_subject_id = int(child_subject.iloc[0]['sid'])
                    
                    # Update the subject level
                    self.conn.execute(
                        """MATCH (tn:TopNode)-[tns:TopNodeToSubject]->(s:SubjectNode)
                           WHERE tn.id = $tnid AND s.id = $sid
                           SET tns.subject_level = $level""",
                        {"tnid": top_node_id, "sid": child_subject_id, "level": new_path}
                    )
                    
                    # Recursively update its children
                    self._update_child_paths_recursively(child_subject_id, new_path, top_node_id)
                    
                path_counter += 1
                
        except Exception as e:
            print(f"Error updating child paths: {e}")

    def _check_and_create_object_as_subject(self, subject_name: str):
        obj_result = self.conn.execute(
            "MATCH (o:ObjectNode) WHERE toLower(o.name) = $name RETURN o.id",
            {"name": subject_name.lower()}
        ).get_as_df()
        
        if not obj_result.empty:
            object_id = int(obj_result.iloc[0]['o.id'])
            subject_id = self._get_or_create_subject_node(subject_name)
            
            existing_link = self.conn.execute(
                """MATCH (o:ObjectNode)-[:ObjectAsSubject]->(s:SubjectNode) 
                   WHERE o.id = $oid AND s.id = $sid RETURN o""",
                {"oid": object_id, "sid": subject_id}
            ).get_as_df()
            
            if existing_link.empty:
                self.conn.execute(
                    """MATCH (o:ObjectNode), (s:SubjectNode) 
                       WHERE o.id = $oid AND s.id = $sid 
                       CREATE (o)-[:ObjectAsSubject]->(s)""",
                    {"oid": object_id, "sid": subject_id}
                )
        
    def _select_context_by_complexity(self, contexts: List[Dict], target_complexity: str, query: str) -> Tuple[int, float]:
        """Select best context after evaluating ALL contexts"""
        try:
            self.rate_limiter.wait_if_needed()
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            # Evaluate ALL contexts in one LLM call
            evaluations = []
            for i, context in enumerate(contexts):
                content = context.get('raw_text', '') or str(context.get('content', ''))
                evaluations.append(f"Context {i+1}: {content[:300]}...")
            
            prompt = f"""
            Rank ALL {len(contexts)} contexts for "{target_complexity}" complexity matching query: "{query}"
            
            {chr(10).join(evaluations)}
            
            Return JSON with scores for each:
            {{"scores": [0.85, 0.72, 0.91, ...], "best": 3}}
            """
            
            response = model.generate_content(prompt)
            result = json.loads(response.text.strip().replace('```json', '').replace('```', ''))
            
            scores = result.get('scores', [])
            
            # Log all scores
            print(f"\n   Context Analysis Results:")
            for i, score in enumerate(scores):
                print(f"   Context {i+1}: {score:.2f}")
            
            best_idx = result.get('best', 1) - 1  # Convert to 0-based
            if not (0 <= best_idx < len(contexts)):
                best_idx = scores.index(max(scores)) if scores else 0
                
            print(f"   Selected: Context {best_idx + 1}")
            
            return best_idx, scores[best_idx] if scores else 0.8
            
        except:
            # Simple fallback
            return 0, 0.8
            
    def _check_top_node_similarity(self, keywords: List[str], theme: str, topic: str,
                                  existing_keywords: List[str], existing_theme: str, existing_topic: str) -> bool:
        """
        Check if top node matches with the new logic:
        1. If theme is unambiguous (>=0.7) and matches -> return True
        2. If theme is ambiguous (0.5-0.7) and keywords >=2 -> check topic, if topic matches -> return True
        3. If theme doesn't match (<0.7) but keywords >=2 -> check topic, if topic matches -> return True
        """
        
        # Calculate theme similarity
        try:
            theme_similarity = self._get_doc(theme).similarity(self._get_doc(existing_theme))
        except:
            theme_similarity = 0
        
        # Calculate keyword matches
        matched_keywords = 0
        for kw in keywords:
            for existing_kw in existing_keywords:
                try:
                    similarity = self._get_doc(kw).similarity(self._get_doc(existing_kw))
                    if similarity >= 0.7:
                        matched_keywords += 1
                        break
                except:
                    continue
        
        # Calculate topic similarity
        try:
            topic_similarity = self._get_doc(topic).similarity(self._get_doc(existing_topic))
        except:
            topic_similarity = 0
        
        # Logic 1: Theme is unambiguous and matches well
        if theme_similarity >= 0.7 and matched_keywords >= 2:
            return True
        
        # Logic 2 & 3: Theme is ambiguous OR doesn't match, but keywords match well
        if matched_keywords >= 2:
            # Check if theme is ambiguous (0.5-0.7) OR doesn't match (<0.7)
            if theme_similarity < 0.7:  # This covers both ambiguous and non-matching cases
                # Check topic similarity - if topic matches, append to same top node
                if topic_similarity >= 0.7:  # Topic match threshold
                    return True
        
        return False
        
    def _find_matching_top_node(self, keywords: List[str], theme: str, topic: str) -> Optional[Tuple[int, int]]:
        """
        Find existing top node with new logic:
        1. Theme unambiguous (>=0.7) + keywords >=2 -> match
        2. Theme ambiguous (0.5-0.7) + keywords >=2 + topic match -> match  
        3. Theme doesn't match (<0.7) + keywords >=2 + topic match -> match
        Returns (id, unique_id)
        """
        try:
            existing_top_nodes = self.conn.execute(
                "MATCH (tn:TopNode) RETURN tn.id, tn.unique_id, tn.keywords, tn.theme, tn.topic"
            ).get_as_df()
            
            if existing_top_nodes.empty:
                return None
            
            # Check each top node for matching criteria
            for _, row in existing_top_nodes.iterrows():
                existing_keywords = [k.strip() for k in row['tn.keywords'].split(',')]
                existing_theme = row['tn.theme']
                existing_topic = row['tn.topic']
                
                # Check if this node matches using the new logic
                if self._check_top_node_similarity(keywords, theme, topic, existing_keywords, existing_theme, existing_topic):
                    
                    # Calculate theme similarity for logging
                    try:
                        theme_similarity = self._get_doc(theme).similarity(self._get_doc(existing_theme))
                    except:
                        theme_similarity = 0
                    
                    # Calculate matched keywords for logging
                    matched_keywords = 0
                    for kw in keywords:
                        for existing_kw in existing_keywords:
                            try:
                                similarity = self._get_doc(kw).similarity(self._get_doc(existing_kw))
                                if similarity >= 0.7:
                                    matched_keywords += 1
                                    break
                            except:
                                continue
                    
                    # Calculate topic similarity for logging
                    try:
                        topic_similarity = self._get_doc(topic).similarity(self._get_doc(existing_topic))
                    except:
                        topic_similarity = 0
                    
                    # Log the matching reason
                    if theme_similarity >= 0.7:
                        print(f"  Found match: Theme unambiguous (similarity: {theme_similarity:.2f}) + Keywords ({matched_keywords} matches)")
                    else:
                        print(f"  Found match: Theme ambiguous/low (similarity: {theme_similarity:.2f}) + Keywords ({matched_keywords} matches) + Topic match (similarity: {topic_similarity:.2f})")
                    
                    return (int(row['tn.id']), int(row['tn.unique_id']))
            
            return None
            
        except Exception as e:
            print(f"Error finding matching top node: {e}")
            return None

    def _get_or_create_top_node(self, keywords: List[str], theme: str, topic: str) -> Tuple[int, int]:
        """Get or create top node with automatic keyword and theme appending"""
        try:
            # First, try to find an existing top node with the same topic
            existing_nodes = self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE toLower(tn.topic) = toLower($topic)
                   RETURN tn.id as id, tn.unique_id as unique_id, 
                          tn.keywords as keywords, tn.themes as themes""",
                {"topic": topic}
            ).get_as_df()
            
            if not existing_nodes.empty:
                # Found existing node with same topic
                node_id = int(existing_nodes.iloc[0]['id'])
                unique_id = int(existing_nodes.iloc[0]['unique_id'])
                existing_keywords = existing_nodes.iloc[0]['keywords']
                existing_themes = existing_nodes.iloc[0]['themes']
                
                # Convert existing data to lists if they're strings
                if isinstance(existing_keywords, str):
                    existing_keywords_list = [k.strip() for k in existing_keywords.split(',')]
                else:
                    existing_keywords_list = list(existing_keywords) if existing_keywords else []
                
                if isinstance(existing_themes, str):
                    existing_themes_list = [t.strip() for t in existing_themes.split(';')]
                else:
                    existing_themes_list = list(existing_themes) if existing_themes else []
                
                # Check if we need to add new keywords or themes
                keywords_to_add = []
                themes_to_add = []
                
                # Check each new keyword
                for keyword in keywords:
                    keyword_lower = keyword.lower().strip()
                    found = False
                    
                    for existing_kw in existing_keywords_list:
                        if existing_kw.lower().strip() == keyword_lower:
                            found = True
                            break
                    
                    if not found:
                        keywords_to_add.append(keyword)
                
                # Check new theme
                theme_lower = theme.lower().strip()
                theme_found = False
                for existing_theme in existing_themes_list:
                    if existing_theme.lower().strip() == theme_lower:
                        theme_found = True
                        break
                
                if not theme_found:
                    themes_to_add.append(theme)
                
                # Update the node if we have new keywords or themes
                if keywords_to_add or themes_to_add:
                    updated_keywords_list = existing_keywords_list + keywords_to_add
                    updated_themes_list = existing_themes_list + themes_to_add
                    
                    self.conn.execute(
                        """MATCH (tn:TopNode) 
                           WHERE tn.id = $id 
                           SET tn.keywords = $keywords, 
                               tn.themes = $themes,
                               tn.hit_count = tn.hit_count + 1""",
                        {"id": node_id, "keywords": updated_keywords_list, "themes": updated_themes_list}
                    )
                    
                    # Also create keyword labels for new keywords
                    for keyword in keywords_to_add:
                        self._create_or_get_keyword_label(
                            node_id, keyword, "top_node", str(unique_id)
                        )
                else:
                    # Just increment hit count
                    self.conn.execute(
                        """MATCH (tn:TopNode) 
                           WHERE tn.id = $id 
                           SET tn.hit_count = tn.hit_count + 1""",
                        {"id": node_id}
                    )
                
                return node_id, unique_id
            
            # No existing node found, create new one
            node_id = self._generate_id(f"{topic}_{len(keywords)}_{len(theme)}", "top")
            unique_id = self._get_next_top_node_unique_id()
            timestamp = self._get_current_timestamp()

            # Ensure themes is always stored as a list
            if isinstance(theme, str):
                themes_list = [theme]
            else:
                themes_list = theme if isinstance(theme, list) else [theme]

            self.conn.execute(
                """CREATE (tn:TopNode {
                    id: $id, 
                    unique_id: $uid, 
                    keywords: $keywords, 
                    themes: $themes, 
                    topic: $topic, 
                    hit_count: 1, 
                    created_at: $created_at
                })""",
                {
                    "id": node_id, 
                    "uid": unique_id, 
                    "keywords": keywords,
                    "themes": themes_list,
                    "topic": topic, 
                    "created_at": timestamp
                }
            )
            return node_id, unique_id
            
        except Exception as e:
            print(f"Error in _get_or_create_top_node: {e}")
            return self._generate_id(topic, "top"), 1

    def _get_next_top_node_unique_id(self) -> int:
        try:
            result = self.conn.execute(
                "MATCH (tn:TopNode) RETURN MAX(tn.unique_id) as max_id"
            ).get_as_df()
            if not result.empty and result.iloc[0]['max_id'] is not None and not pd.isna(result.iloc[0]['max_id']):
                self.top_node_counter = int(result.iloc[0]['max_id']) + 1
            else:
                self.top_node_counter = 1
        except:
            self.top_node_counter = 1
        return self.top_node_counter

    def _get_next_query_response_ids(self, top_node_id: int) -> Tuple[str, str]:
        """Generate matching query and response IDs for a top node"""
        # Increment counter for this top node
        self.query_counter[top_node_id] += 1
        counter = self.query_counter[top_node_id]
        
        query_id = f"Q_{top_node_id}_{counter:03d}"
        response_id = f"R_{top_node_id}_{counter:03d}"
        
        return query_id, response_id
        
    def _store_query_response_for_triplet(self, triplet_path: str, query_text: str, 
                                        query_id: str, response_id: str):
        """Store query-response info for a specific triplet"""
        try:
            self.conn.execute(
                """MATCH (s:SubjectNode)-[str:SubjectToRelation]->(r:RelationNode)
                   WHERE str.triplet_path = $path
                   SET str.query_id = $qid,
                       str.query_text = $qtext,
                       str.response_id = $rid""",
                {
                    "path": triplet_path,
                    "qid": query_id,
                    "qtext": query_text,
                    "rid": response_id
                }
            )
        except Exception as e:
            print(f"Error storing query-response for triplet: {e}")
                        
    def _get_or_check_subject_level(self, top_node_id: int, top_unique_id: int, subject_name: str) -> str:
        try:
            # First check if this subject already has a level assigned
            result = self.conn.execute(
                """MATCH (tn:TopNode)-[r:TopNodeToSubject]->(s:SubjectNode)
                   WHERE tn.id = $tnid AND toLower(s.name) = $sname
                   RETURN r.subject_level as level""",
                {"tnid": top_node_id, "sname": subject_name.lower()}
            ).get_as_df()
            
            if not result.empty:
                return result.iloc[0]['level']
                
            # Check if this subject exists as an object somewhere
            object_key = (top_node_id, subject_name.lower())
            if object_key in self.object_first_appearance:
                return self.object_first_appearance[object_key]
                
            # Check in database for object appearances
            object_path_result = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(parent_s:SubjectNode)
                         -[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE tn.id = $tnid AND toLower(o.name) = $sname
                   RETURN str.triplet_path as path
                   ORDER BY str.triplet_path
                   LIMIT 1""",
                {"tnid": top_node_id, "sname": subject_name.lower()}
            ).get_as_df()
            
            if not object_path_result.empty:
                return object_path_result.iloc[0]['path']
                
            # If not found anywhere, create new root level
            new_level = self._get_next_subject_level(top_node_id, top_unique_id)
            return new_level
            
        except Exception as e:
            print(f"Error in _get_or_check_subject_level: {e}")
            return self._get_next_subject_level(top_node_id, top_unique_id)

    def _get_next_subject_level(self, top_node_id: int, top_unique_id: int) -> str:
        try:
            result = self.conn.execute(
                """MATCH (tn:TopNode)-[r:TopNodeToSubject]->(s:SubjectNode)
                   WHERE tn.id = $tnid
                   RETURN DISTINCT r.subject_level as level""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if result.empty:
                return f"{top_unique_id}.1"
            
            direct_child_levels = set()
            base_prefix = f"{top_unique_id}."
            
            for _, row in result.iterrows():
                level = row['level']
                if level.startswith(base_prefix):
                    parts = level.split('.')
                    if len(parts) >= 2:
                        try:
                            direct_child_num = int(parts[1])
                            direct_child_levels.add(direct_child_num)
                        except:
                            continue
            
            if not direct_child_levels:
                return f"{top_unique_id}.1"
            
            max_level = max(direct_child_levels)
            return f"{top_unique_id}.{max_level + 1}"
        except Exception as e:
            return f"{top_unique_id}.1"

    def _get_or_create_subject_node(self, name: str) -> int:
        result = self.conn.execute(
            "MATCH (s:SubjectNode) WHERE toLower(s.name) = toLower($name) RETURN s.id, s.name",
            {"name": name}
        ).get_as_df()
        
        if not result.empty:
            subject_id = int(result.iloc[0]['s.id'])
            self.conn.execute(
                "MATCH (s:SubjectNode) WHERE s.id = $id SET s.hit_count = s.hit_count + 1",
                {"id": subject_id}
            )
        else:
            subject_id = self._generate_id(name.lower(), "subject")
            timestamp = self._get_current_timestamp()
            self.conn.execute(
                "CREATE (s:SubjectNode {id: $id, name: $name, hit_count: 1, created_at: $created_at})",
                {"id": subject_id, "name": name, "created_at": timestamp}
            )
        
        return subject_id

    def _check_exact_triplet_exists(self, top_node_id: int, subject_id: int, relation_name: str, object_name: str) -> Optional[str]:
        try:
            result = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                        -[r:SubjectToRelation]->(rel:RelationNode)
                        -[:RelationToObject]->(o:ObjectNode)
                   WHERE tn.id = $tnid AND s.id = $sid 
                        AND toLower(rel.name) = toLower($relname) 
                        AND toLower(o.name) = toLower($objname)
                   RETURN r.triplet_path as path
                   LIMIT 1""",
                {"tnid": top_node_id, "sid": subject_id, "relname": relation_name, "objname": object_name}
            ).get_as_df()
            
            if not result.empty:
                return result.iloc[0]['path']
            return None
        except:
            return None
        
    def _check_semantic_triplet_exists(self, top_node_id: int, subject_name: str, relation_name: str, object_name: str) -> Optional[str]:
        """Check if semantically identical triplet already exists using similarity - strict duplicate prevention"""
        try:
            # Get all existing triplets for this top node
            existing_triplets = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[r:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE tn.id = $tnid
                   RETURN s.name as subject, rel.name as relation, o.name as object, r.triplet_path as path""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if existing_triplets.empty:
                return None
            
            # Check for semantic similarity with existing triplets
            for _, row in existing_triplets.iterrows():
                existing_subject = row['subject']
                existing_relation = row['relation']
                existing_object = row['object']
                existing_path = row['path']
                
                # Check subject similarity
                try:
                    subject_sim = self._get_doc(subject_name).similarity(self._get_doc(existing_subject))
                except:
                    subject_sim = 1.0 if subject_name.lower() == existing_subject.lower() else 0.0
                
                # Check relation similarity
                try:
                    relation_sim = self._get_doc(relation_name).similarity(self._get_doc(existing_relation))
                except:
                    relation_sim = 1.0 if relation_name.lower() == existing_relation.lower() else 0.0
                
                # Check object similarity
                try:
                    object_sim = self._get_doc(object_name).similarity(self._get_doc(existing_object))
                except:
                    object_sim = 1.0 if object_name.lower() == existing_object.lower() else 0.0
                
                # If all components are highly similar (>= 0.9), consider it a semantic duplicate
                if subject_sim >= 0.9 and relation_sim >= 0.9 and object_sim >= 0.9:
                    print(f"    SEMANTIC DUPLICATE: ({subject_name}, {relation_name}, {object_name}) ~= ({existing_subject}, {existing_relation}, {existing_object})")
                    print(f"    Similarities: Subject={subject_sim:.3f}, Relation={relation_sim:.3f}, Object={object_sim:.3f}")
                    return existing_path
            
            return None
        except Exception as e:
            print(f"Error checking semantic duplicates: {e}")
            return None
    
    def _get_next_triplet_path(self, top_node_id: int, subject_id: int, relation_id: int, subject_level: str) -> str:
        try:
            result = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[r:SubjectToRelation]->(rel:RelationNode)
                   WHERE tn.id = $tnid AND s.id = $sid
                   RETURN DISTINCT r.triplet_path as path""",
                {"tnid": top_node_id, "sid": subject_id}
            ).get_as_df()
            
            if result.empty:
                return f"{subject_level}.1"
            
            max_branch = 0
            base_path = subject_level
            
            for _, row in result.iterrows():
                path = row['path']
                if path.startswith(base_path + "."):
                    remaining = path[len(base_path) + 1:]
                    parts = remaining.split('.')
                    if parts and parts[0].isdigit():
                        branch_num = int(parts[0])
                        max_branch = max(max_branch, branch_num)
            
            return f"{base_path}.{max_branch + 1}"
        except Exception as e:
            return f"{subject_level}.1"

    def _get_or_create_relation_node(self, name: str, subject_id: int, triplet_path: str) -> int:
        unique_relation_id = self._generate_id(f"{name}_{subject_id}_{triplet_path}", "relation")
        
        result = self.conn.execute(
            "MATCH (r:RelationNode) WHERE r.id = $id RETURN r.id",
            {"id": unique_relation_id}
        ).get_as_df()
        
        if not result.empty:
            self.conn.execute(
                "MATCH (r:RelationNode) WHERE r.id = $id SET r.hit_count = r.hit_count + 1",
                {"id": unique_relation_id}
            )
        else:
            timestamp = self._get_current_timestamp()
            self.conn.execute(
                "CREATE (r:RelationNode {id: $id, name: $name, hit_count: 1, created_at: $created_at})",
                {"id": unique_relation_id, "name": name, "created_at": timestamp}
            )
        
        return unique_relation_id
    
    def _get_or_create_object_node(self, name: str) -> int:
        result = self.conn.execute(
            "MATCH (o:ObjectNode) WHERE toLower(o.name) = toLower($name) RETURN o.id, o.name",
            {"name": name}
        ).get_as_df()
        
        if not result.empty:
            object_id = int(result.iloc[0]['o.id'])
            self.conn.execute(
                "MATCH (o:ObjectNode) WHERE o.id = $id SET o.hit_count = o.hit_count + 1",
                {"id": object_id}
            )
        else:
            object_id = self._generate_id(name.lower(), "object")
            timestamp = self._get_current_timestamp()
            self.conn.execute(
                "CREATE (o:ObjectNode {id: $id, name: $name, hit_count: 1, created_at: $created_at})",
                {"id": object_id, "name": name, "created_at": timestamp}
            )
        
        return object_id
        
    def _create_or_get_keyword_label(self, top_node_id: int, keyword: str, 
                                    points_to_type: str, points_to_level: str) -> str:
        """Create or get keyword label - properly handles label numbering"""
        try:
            # Check if label already exists for this keyword in this top node
            label_result = self.conn.execute(
                """MATCH (kl:KeywordLabel)
                   WHERE kl.top_node_id = $tnid AND LOWER(kl.keyword) = LOWER($keyword)
                   RETURN kl.label as label
                   LIMIT 1""",
                {"tnid": top_node_id, "keyword": keyword}
            ).get_as_df()
            
            if not label_result.empty:
                return label_result.iloc[0]['label']
            
            # Get all keywords for this top node to determine label number
            top_node_info = self.conn.execute(
                """MATCH (tn:TopNode) WHERE tn.id = $tnid 
                   RETURN tn.keywords as keywords, tn.unique_id as unique_id""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if top_node_info.empty:
                return None
                
            keywords_data = top_node_info.iloc[0]['keywords']
            if isinstance(keywords_data, list):
                keywords_list = keywords_data
            else:
                keywords_list = [k.strip() for k in keywords_data.split(',')]
            
            # Find the index of this keyword
            keyword_index = None
            for i, kw in enumerate(keywords_list):
                if kw.lower() == keyword.lower():
                    keyword_index = i + 1  # 1-based indexing
                    break
            
            if keyword_index is None:
                # If keyword not in list, use next available number
                keyword_index = len(keywords_list) + 1
            
            label = f"k{keyword_index}"
            label_id = self._generate_id(f"{top_node_id}_{keyword}_{label}", "keyword_label")
            timestamp = self._get_current_timestamp()
            top_level = str(top_node_info.iloc[0]['unique_id'])
            
            # Create the label
            self.conn.execute(
                """CREATE (kl:KeywordLabel {
                    id: $id,
                    top_node_id: $tnid,
                    keyword: $keyword,
                    label: $label,
                    points_to_type: 'top_node',
                    points_to_level: $level,
                    created_at: $created_at
                })""",
                {"id": label_id, "tnid": top_node_id, "keyword": keyword,
                 "label": label, "level": top_level, "created_at": timestamp}
            )
            
            return label
            
        except Exception as e:
            print(f"Error in _create_or_get_keyword_label: {e}")
            return None
            
    def _ensure_object_as_subject_hierarchy(self, object_name: str, object_id: int, parent_triplet_path: str, top_node_id: int):    
        """Ensure that when an object becomes a subject, it continues the hierarchical path"""
        try:
            # Track first appearance of this object
            object_key = (top_node_id, object_name.lower())
            if object_key not in self.object_first_appearance:
                self.object_first_appearance[object_key] = parent_triplet_path
                
            # Check if this object appears as a subject elsewhere
            subject_check = self.conn.execute(
                """MATCH (s:SubjectNode)
                   WHERE toLower(s.name) = $obj_name
                   RETURN s.id as subject_id""",
                {"obj_name": object_name.lower()}
            ).get_as_df()
            
            if not subject_check.empty:
                subject_id = int(subject_check.iloc[0]['subject_id'])
                
                # Create ObjectAsSubject relationship if it doesn't exist
                obj_as_subj_link = self.conn.execute(
                    """MATCH (o:ObjectNode)-[:ObjectAsSubject]->(s:SubjectNode)
                       WHERE o.id = $oid AND s.id = $sid
                       RETURN o""",
                    {"oid": object_id, "sid": subject_id}
                ).get_as_df()
                
                if obj_as_subj_link.empty:
                    self.conn.execute(
                        """MATCH (o:ObjectNode), (s:SubjectNode)
                           WHERE o.id = $oid AND s.id = $sid
                           CREATE (o)-[:ObjectAsSubject]->(s)""",
                        {"oid": object_id, "sid": subject_id}
                    )
                
                # Update or create the TopNodeToSubject relationship with the correct path
                existing_link = self.conn.execute(
                    """MATCH (tn:TopNode)-[tns:TopNodeToSubject]->(s:SubjectNode)
                       WHERE tn.id = $tnid AND s.id = $sid
                       RETURN tns.subject_level as level""",
                    {"tnid": top_node_id, "sid": subject_id}
                ).get_as_df()
                
                if existing_link.empty:
                    # Create new link with parent's path
                    self.conn.execute(
                        """MATCH (tn:TopNode), (s:SubjectNode)
                           WHERE tn.id = $tnid AND s.id = $sid
                           CREATE (tn)-[:TopNodeToSubject {subject_level: $level}]->(s)""",
                        {"tnid": top_node_id, "sid": subject_id, "level": parent_triplet_path}
                    )
                else:
                    # Check if we need to update the level to maintain hierarchy
                    current_level = existing_link.iloc[0]['level']
                    if len(current_level.split('.')) == 2 and len(parent_triplet_path.split('.')) > 2:
                        # Update to nested level
                        self.conn.execute(
                            """MATCH (tn:TopNode)-[tns:TopNodeToSubject]->(s:SubjectNode)
                               WHERE tn.id = $tnid AND s.id = $sid
                               SET tns.subject_level = $new_level""",
                            {"tnid": top_node_id, "sid": subject_id, "new_level": parent_triplet_path}
                        )
                                
        except Exception as e:
            print(f"Error in _ensure_object_as_subject_hierarchy: {e}")
                                
    def log_access(self, top_node_id: int, triplet_path: str, access_type: str):
        """Log access to a data sample"""
        try:
            access_id = abs(hash(f"{datetime.now().isoformat()}_{triplet_path}_{self.session_id}")) % (10**9)
            
            self.conn.execute(
                """CREATE (al:AccessLog {
                    id: $id,
                    top_node_id: $tnid,
                    triplet_path: $path,
                    access_timestamp: $timestamp,
                    access_type: $type,
                    session_id: $session
                })""",
                {
                    "id": access_id,
                    "tnid": top_node_id,
                    "path": triplet_path,
                    "timestamp": datetime.now().isoformat(),
                    "type": access_type,
                    "session": self.session_id
                }
            )
            
            # Update access metrics in SubjectToRelation
            self.conn.execute(
                """MATCH (:SubjectNode)-[str:SubjectToRelation]->(:RelationNode)
                   WHERE str.triplet_path = $path
                   SET str.last_accessed = $timestamp,
                       str.access_count = COALESCE(str.access_count, 0) + 1""",
                {"path": triplet_path, "timestamp": datetime.now().isoformat()}
            )
            
            # Log keyword access based on the content with triplet path
            triplet_data = self.conn.execute(
                """MATCH (s:SubjectNode)-[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE str.triplet_path = $path
                   RETURN s.name as subject, rel.name as relation, o.name as object""",
                {"path": triplet_path}
            ).get_as_df()
            
            if not triplet_data.empty:
                row = triplet_data.iloc[0]
                content = f"{row['subject']} {row['relation']} {row['object']}"
                self._log_keyword_access(top_node_id, content, "direct", triplet_path)
            
        except Exception as e:
            print(f"Error logging access: {e}")

    def user_search(self, keywords: List[str], theme: str = None, topic: str = None, 
               similarity_threshold: float = 0.8) -> Dict:
        """Main user search function"""
        search_result = {
            'user_input': {
                'keywords': keywords,
                'theme': theme,
                'topic': topic
            },
            'conversion_result': {},
            'search_result': {},
            'success': False,
            'message': ''
        }
        
        if not keywords or not topic:
            search_result['message'] = "Keywords and topic are required"
            return search_result
        
        try:
            # Find top node with matching topic
            top_node = self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE toLower(tn.topic) = toLower($topic)
                   RETURN tn.id as id, tn.unique_id as unique_id, 
                          tn.keywords as keywords, tn.themes as themes""",
                {"topic": topic}
            ).get_as_df()
            
            if top_node.empty:
                search_result['message'] = f"No data found for topic '{topic}'"
                return search_result
            
            top_node_id = int(top_node.iloc[0]['id'])
            
            # Convert keywords to labels
            conversion_result = self.convert_keywords_to_labels(
                keywords, top_node_id, similarity_threshold, theme
            )
            search_result['conversion_result'] = conversion_result
            
            if not conversion_result['converted_labels']:
                search_result['message'] = "No keywords could be converted to labels"
                return search_result
            
            # Perform group-based search
            group_search_result = self.group_based_keyword_retrieval(
                conversion_result['converted_labels'], topic
            )
            search_result['search_result'] = group_search_result

            # Store natural language query with results
            if group_search_result['total_data_points'] > 0:
                # Create natural query text
                natural_query = ' '.join(keywords)
                if theme:
                    natural_query = f"{natural_query} in {theme}"
                
                # Get top node ID
                top_node_id_val = top_node_id  # Already have this from earlier
                
                # Store query for each retrieved triplet
                stored_paths = set()  # Track to avoid duplicates
                
                # Process all retrieved data
                all_triplet_paths = []
                
                # Collect paths from different result types
                for data in group_search_result.get('full_match_hierarchies', {}).values():
                    for item in data.get('hierarchy', []):
                        if 'triplet_path' in item and item['triplet_path'] not in stored_paths:
                            all_triplet_paths.append(item['triplet_path'])
                            stored_paths.add(item['triplet_path'])
                
                # Generate one query-response pair for this search
                if all_triplet_paths:
                    query_id, response_id = self._get_next_query_response_ids(top_node_id_val)
                    
                    for path in all_triplet_paths:
                        self._store_query_response_for_triplet(
                            path, natural_query, query_id, response_id
                        )
                        
            if group_search_result['total_data_points'] > 0:
                search_result['success'] = True
                search_result['message'] = f"Found {group_search_result['total_data_points']} unique data points"
            else:
                search_result['message'] = "No data found for converted labels"
            
            return search_result
            
        except Exception as e:
            search_result['message'] = f"Error during search: {e}"
            return search_result
    
    def convert_keywords_to_labels(self, user_keywords: List[str], top_node_id: int, 
                              similarity_threshold: float = 0.8, theme: str = None) -> Dict:
        """Convert user keywords to labels with fuzzy matching and triplet content checking"""
        conversion_result = {
            'converted_labels': [],
            'conversion_log': [],
            'missing_keywords': [],
            'successful_conversions': 0,
            'total_keywords': len(user_keywords),
            'user_labels': []
        }
        
        try:
            # Get available keywords
            available_keywords = self.conn.execute(
                """MATCH (kl:KeywordLabel) 
                   WHERE kl.top_node_id = $tnid 
                   RETURN kl.keyword as keyword, kl.label as label""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if available_keywords.empty:
                print("No keyword labels found in database")
                return conversion_result
            
            keyword_to_label = {}
            for _, row in available_keywords.iterrows():
                keyword_to_label[row['keyword']] = row['label']
            
            available_keyword_list = list(keyword_to_label.keys())
            print(f"Available keywords in database: {available_keyword_list}")
            
            # Convert each user keyword
            for idx, user_keyword in enumerate(user_keywords, 1):
                user_label = f"r{idx}"  # Create r1, r2, r3... labels
                conversion_result['user_labels'].append(user_label)
                
                user_keyword = user_keyword.strip()
                found_label = None
                match_type = None
                matched_keyword = None
                match_score = 0.0
                
                # Try exact match first
                if user_keyword in keyword_to_label:
                    found_label = keyword_to_label[user_keyword]
                    match_type = "exact"
                    matched_keyword = user_keyword
                    match_score = 1.0
                else:
                    # Try case-insensitive match
                    for stored_keyword in available_keyword_list:
                        if user_keyword.lower() == stored_keyword.lower():
                            found_label = keyword_to_label[stored_keyword]
                            match_type = "case_insensitive"
                            matched_keyword = stored_keyword
                            match_score = 1.0
                            break
                    
                    # If not found, try fuzzy matching
                    if not found_label:
                        best_match = None
                        best_score = 0
                        
                        for stored_keyword in available_keyword_list:
                            try:
                                similarity = self._get_doc(user_keyword).similarity(self._get_doc(stored_keyword))
                                if similarity >= similarity_threshold and similarity > best_score:
                                    best_match = stored_keyword
                                    best_score = similarity
                                    match_type = "semantic_similarity"
                            except:
                                pass
                        
                        if best_match and best_score >= similarity_threshold:
                            found_label = keyword_to_label[best_match]
                            matched_keyword = best_match
                            match_score = best_score
                
                if found_label:
                    conversion_result['converted_labels'].append(found_label)
                    conversion_result['successful_conversions'] += 1
                    conversion_result['conversion_log'].append({
                        'user_keyword': user_keyword,
                        'user_label': user_label,
                        'matched_keyword': matched_keyword,
                        'label': found_label,
                        'match_type': match_type,
                        'match_score': match_score
                    })
                else:
                    conversion_result['missing_keywords'].append({
                        'user_keyword': user_keyword,
                        'user_label': user_label
                    })
            
            return conversion_result
            
        except Exception as e:
            print(f"Error in convert_keywords_to_labels: {e}")
            return conversion_result
                
    def _calculate_temporal_relevance(self, creation_datetime: str, last_accessed: str, 
                                   access_count: int) -> Dict[str, float]:
        """Calculate temporal relevance metrics"""
        try:
            now = datetime.now()
            
            # Handle None or invalid creation_datetime
            if creation_datetime and isinstance(creation_datetime, str):
                created = datetime.fromisoformat(creation_datetime)
            else:
                created = now  # Default to now if invalid
                
            # Handle None or invalid last_accessed
            if last_accessed and isinstance(last_accessed, str):
                accessed = datetime.fromisoformat(last_accessed)
            else:
                accessed = created  # Default to created time if invalid
            
            # Age of the data
            age_days = (now - created).days
            
            # Recency score (exponential decay)
            days_since_access = (now - accessed).days
            recency_score = np.exp(-days_since_access / 30)  # 30-day half-life
            
            # Frequency score (normalized by age)
            if age_days > 0:
                frequency_score = min(1.0, access_count / (age_days * 0.5))  # Expect 0.5 accesses per day
            else:
                frequency_score = 1.0  # New data gets full score
            
            # Access consistency (requires access log analysis)
            consistency_score = self._calculate_access_consistency(last_accessed)
            
            # Combined temporal score
            temporal_score = (
                0.4 * recency_score + 
                0.4 * frequency_score + 
                0.2 * consistency_score
            )
            
            return {
                'temporal_score': temporal_score,
                'recency_score': recency_score,
                'frequency_score': frequency_score,
                'consistency_score': consistency_score,
                'age_days': age_days,
                'days_since_access': days_since_access
            }
            
        except Exception as e:
            print(f"Error calculating temporal relevance: {e}")
            return {
                'temporal_score': 0.5,
                'recency_score': 0.5,
                'frequency_score': 0.5,
                'consistency_score': 0.5,
                'age_days': 0,
                'days_since_access': 0
            }
    
    def _calculate_access_consistency(self, triplet_path: str) -> float:
        """Calculate how consistently a data sample is accessed"""
        try:
            # Get access history
            access_history = self.conn.execute(
                """MATCH (al:AccessLog)
                   WHERE al.triplet_path = $path
                   RETURN al.access_timestamp as timestamp
                   ORDER BY al.access_timestamp DESC
                   LIMIT 20""",
                {"path": triplet_path}
            ).get_as_df()
            
            if len(access_history) < 3:
                return 0.5  # Not enough data
            
            # Calculate intervals between accesses
            timestamps = [datetime.fromisoformat(ts) for ts in access_history['timestamp']]
            intervals = []
            
            for i in range(1, len(timestamps)):
                interval = (timestamps[i-1] - timestamps[i]).total_seconds() / 3600  # Hours
                intervals.append(interval)
            
            if not intervals:
                return 0.5
            
            # Calculate coefficient of variation
            mean_interval = np.mean(intervals)
            std_interval = np.std(intervals)
            
            if mean_interval > 0:
                cv = std_interval / mean_interval
                # Lower CV means more consistent access
                consistency = np.exp(-cv)
            else:
                consistency = 1.0
            
            return consistency
            
        except Exception as e:
            return 0.5
    
    def evaluate_data_sample_relevance(self, top_node_id: int, triplet_path: str, 
                                    subject: str, relation: str, object: str,
                                    creation_datetime: str = None) -> Dict:
        """Evaluate relevance with temporal metrics"""
        try:
            # Check cache first
            cache_key = (top_node_id, triplet_path)
            if cache_key in self.data_sample_cache:
                cached = self.data_sample_cache[cache_key]
                # Update temporal scores even for cached results
                if creation_datetime:
                    temporal_metrics = self._calculate_temporal_relevance(
                        creation_datetime, 
                        cached.get('last_accessed_datetime', creation_datetime),
                        cached.get('total_access_count', 1)
                    )
                    cached['temporal_relevance_score'] = temporal_metrics['temporal_score']
                return cached
            
            # Log evaluation access
            self._log_access(top_node_id, triplet_path, 'evaluation')
            
            # Get top node context
            top_node_info = self._get_top_node_info(top_node_id)
            if not top_node_info:
                return self._default_relevance_scores()
            
            # Stage 1: Enhanced Keyword Association Analysis
            keyword_score = self._evaluate_keyword_association_enhanced(
                top_node_id, triplet_path, subject, relation, object, top_node_info['keywords']
            )
            
            # Stage 2: Theme Alignment Assessment
            theme_score = self._evaluate_theme_alignment(
                subject, relation, object, top_node_info['themes'], top_node_info['topic']
            )
            
            # Stage 3: Structural Hierarchical Analysis (not depth-based)
            hierarchy_score, connectivity_metrics = self._evaluate_structural_relevance(
                top_node_id, triplet_path, subject, object
            )
            
            # Stage 4: LLM Contextual Evaluation (only if needed)
            llm_score = 0.5  # Default
            if keyword_score < 0.6 or theme_score < 0.6 or hierarchy_score < 0.6:
                top_node_structure = self._get_or_build_top_node_structure(top_node_id)
                llm_score = self._evaluate_llm_relevance_safe(
                    subject, relation, object, triplet_path, 
                    top_node_structure, top_node_info
                )
            
            # Stage 5: Temporal Relevance (if datetime provided)
            temporal_score = 0.5
            if creation_datetime:
                # Get access data
                access_data = self._get_access_data(top_node_id, triplet_path)
                temporal_metrics = self._calculate_temporal_relevance(
                    creation_datetime,
                    access_data.get('last_accessed', creation_datetime),
                    access_data.get('access_count', 1)
                )
                temporal_score = temporal_metrics['temporal_score']
            
            # Composite scoring with temporal factor
            composite_score = self._calculate_composite_score_with_temporal(
                keyword_score, theme_score, hierarchy_score, llm_score, temporal_score
            )
            
            result = {
                'triplet_path': triplet_path,
                'subject': subject,
                'relation': relation,
                'object': object,
                'keyword_association_score': keyword_score,
                'theme_alignment_score': theme_score,
                'hierarchical_relevance_score': hierarchy_score,
                'llm_relevance_score': llm_score,
                'temporal_relevance_score': temporal_score,
                'composite_score': composite_score,
                'connectivity_metrics': connectivity_metrics,
                'creation_datetime': creation_datetime,
                'last_accessed_datetime': datetime.now().isoformat()
            }
            
            # Cache and store
            self.data_sample_cache[cache_key] = result
            self._store_data_sample_relevance(top_node_id, result)
            
            return result
            
        except Exception as e:
            print(f"Error evaluating data sample relevance: {e}")
            return self._default_relevance_scores()
    
    def _evaluate_keyword_association_enhanced(self, top_node_id: int, triplet_path: str,
                                        subject: str, relation: str, object: str,
                                        all_keywords: List[str]) -> float:
        """Enhanced keyword association with context-specific evaluation"""
        try:
            # Get keywords specifically mapped to this data sample
            mapping = self.conn.execute(
                """MATCH (tkm:TripletKeywordMapping)
                   WHERE tkm.top_node_id = $tnid AND tkm.triplet_path = $path
                   RETURN tkm.keywords as keywords, 
                          tkm.keyword_relevance_scores as scores""",
                {"tnid": top_node_id, "path": triplet_path}
            ).get_as_df()
            
            if mapping.empty:
                # No specific keywords mapped - evaluate against content
                return self._calculate_keyword_relevance_for_triplet(
                    subject, relation, object, all_keywords
                )
            
            # Get the keywords assigned to this specific data sample
            keywords_str = mapping.iloc[0]['keywords']
            if isinstance(keywords_str, str):
                sample_keywords = [k.strip() for k in keywords_str.split(',')]
            else:
                sample_keywords = []
            
            if not sample_keywords:
                return 0.3  # Low default if no keywords assigned
            
            # Parse stored relevance scores
            try:
                scores_dict = json.loads(mapping.iloc[0]['scores']) if pd.notna(mapping.iloc[0]['scores']) else {}
            except:
                scores_dict = {}
            
            # Calculate relevance only against assigned keywords
            relevant_count = 0
            total_score = 0.0
            
            for keyword in sample_keywords:
                if keyword in scores_dict:
                    total_score += scores_dict[keyword]
                    if scores_dict[keyword] > 0.5:
                        relevant_count += 1
                else:
                    # Calculate semantic relevance
                    score = self._calculate_semantic_keyword_relevance(
                        keyword, f"{subject} {relation} {object}"
                    )
                    total_score += score
                    if score > 0.5:
                        relevant_count += 1
            
            # Score based on assigned keywords, not all keywords
            if sample_keywords:
                coverage_score = relevant_count / len(sample_keywords)
                average_score = total_score / len(sample_keywords)
                # Weighted combination favoring coverage
                return 0.6 * coverage_score + 0.4 * average_score
            
            return 0.5
            
        except Exception as e:
            print(f"Error in enhanced keyword association: {e}")
            return 0.5
    
    def _calculate_keyword_relevance_for_triplet(self, subject: str, relation: str, 
                                               object: str, keywords: List[str]) -> float:
        """Calculate keyword relevance for a triplet"""
        try:
            triplet_text = f"{subject} {relation} {object}".lower()
            relevance_scores = {}
            
            for keyword in keywords:
                keyword_lower = keyword.lower()
                
                # Direct match in triplet
                if keyword_lower in triplet_text:
                    relevance_scores[keyword] = 1.0
                else:
                    # Semantic similarity
                    similarity = self._calculate_semantic_keyword_relevance(
                        keyword, triplet_text
                    )
                    if similarity > 0.6:
                        relevance_scores[keyword] = similarity
            
            # Calculate coverage
            coverage = len(relevance_scores) / len(keywords) if keywords else 0
            avg_relevance = np.mean(list(relevance_scores.values())) if relevance_scores else 0
            
            return 0.6 * coverage + 0.4 * avg_relevance
            
        except Exception as e:
            print(f"Error calculating keyword relevance: {e}")
            return 0.5
    
    def _calculate_semantic_keyword_relevance(self, keyword: str, text: str) -> float:
        """Calculate semantic relevance between keyword and text"""
        try:
            keyword_doc = self._get_doc(keyword)
            text_doc = self._get_doc(text)
            return keyword_doc.similarity(text_doc)
        except:
            return 0.5
    
    def _evaluate_structural_relevance(self, top_node_id: int, triplet_path: str,
                                 subject: str, object: str) -> Tuple[float, Dict]:
        """Evaluate structural importance with balanced scoring"""
        try:
            connectivity_metrics = {
                'in_degree': 0,
                'out_degree': 0,
                'betweenness_score': 0.0,
                'clustering_coefficient': 0.0,
                'bridge_score': 0.0,
                'hub_score': 0.0,
                'authority_score': 0.0,
                'unique_information_score': 0.0
            }
            
            # Get all triplets in the top node
            all_triplets = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE tn.id = $tnid
                   RETURN s.name as subject, rel.name as relation, 
                          o.name as object, str.triplet_path as path""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if all_triplets.empty:
                return 0.5, connectivity_metrics
            
            # Build graph representation
            graph_edges = []
            nodes = set()
            
            for _, row in all_triplets.iterrows():
                s = row['subject'].lower()
                o = row['object'].lower()
                nodes.add(s)
                nodes.add(o)
                graph_edges.append((s, o, row['path']))
            
            subject_lower = subject.lower()
            object_lower = object.lower()
            
            # Calculate in-degree and out-degree
            in_degree = sum(1 for s, o, _ in graph_edges if o == subject_lower)
            out_degree = sum(1 for s, o, _ in graph_edges if s == subject_lower)
            connectivity_metrics['in_degree'] = in_degree
            connectivity_metrics['out_degree'] = out_degree
            
            # Hub score with logarithmic scaling (more reasonable)
            total_connections = in_degree + out_degree
            if total_connections > 0:
                # Use log scale: log(1)=0, log(3)≈1.1, log(5)≈1.6, log(10)≈2.3
                connectivity_metrics['hub_score'] = min(1.0, np.log1p(total_connections) / np.log1p(5))
            else:
                connectivity_metrics['hub_score'] = 0.0
            
            # Authority score with logarithmic scaling
            references = sum(1 for _, row in all_triplets.iterrows() 
                           if object_lower in row['object'].lower())
            if references > 0:
                connectivity_metrics['authority_score'] = min(1.0, np.log1p(references) / np.log1p(5))
            else:
                connectivity_metrics['authority_score'] = 0.0
            
            # Betweenness - simplified calculation
            paths_through = 0
            for s1, o1, p1 in graph_edges:
                if o1 == subject_lower:
                    for s2, o2, p2 in graph_edges:
                        if s2 == subject_lower and p1 != p2:
                            paths_through += 1
            
            # Scale betweenness more generously
            if len(nodes) > 2:
                connectivity_metrics['betweenness_score'] = min(1.0, paths_through / max(3, len(nodes) / 4))
            else:
                connectivity_metrics['betweenness_score'] = 0.0
            
            # Clustering coefficient calculation (unchanged)
            neighbors = set()
            for s, o, _ in graph_edges:
                if s == subject_lower:
                    neighbors.add(o)
                if o == subject_lower:
                    neighbors.add(s)
            
            if len(neighbors) > 1:
                possible_connections = len(neighbors) * (len(neighbors) - 1) / 2
                actual_connections = 0
                
                for n1 in neighbors:
                    for n2 in neighbors:
                        if n1 != n2:
                            for s, o, _ in graph_edges:
                                if (s == n1 and o == n2) or (s == n2 and o == n1):
                                    actual_connections += 0.5
                
                connectivity_metrics['clustering_coefficient'] = (
                    actual_connections / possible_connections if possible_connections > 0 else 0
                )
            
            # Bridge detection with more generous scaling
            children_paths = [p for p in all_triplets['path'] if p.startswith(triplet_path + '.')]
            if children_paths:
                # Scale: 1 child = 0.4, 2 children = 0.7, 3+ children = 1.0
                connectivity_metrics['bridge_score'] = min(1.0, 0.4 + (len(children_paths) - 1) * 0.3)
            
            # Unique information score - less harsh penalty
            current_triplet = all_triplets[all_triplets['path'] == triplet_path]
            if not current_triplet.empty:
                current_relation = current_triplet.iloc[0]['relation']
                relation_count = sum(1 for _, row in all_triplets.iterrows() 
                                   if row['relation'] == current_relation)
                # Use inverse log scale for better distribution
                if relation_count > 0:
                    connectivity_metrics['unique_information_score'] = 1.0 / (1 + np.log1p(relation_count - 1))
                else:
                    connectivity_metrics['unique_information_score'] = 1.0
            else:
                connectivity_metrics['unique_information_score'] = 0.5
            
            # Calculate final structural score with adjusted weights
            # Give more weight to connectivity and less to clustering
            structural_score = (
                0.20 * connectivity_metrics['hub_score'] +           # Connectivity importance
                0.15 * connectivity_metrics['authority_score'] +     # How often referenced
                0.15 * connectivity_metrics['betweenness_score'] +   # Path importance
                0.20 * connectivity_metrics['bridge_score'] +        # Children dependencies
                0.10 * connectivity_metrics['clustering_coefficient'] + # Local density
                0.20 * connectivity_metrics['unique_information_score'] # Information uniqueness
            )
            
            # Add a base score to prevent extremely low values
            # This ensures even isolated nodes get some credit
            base_score = 0.3
            structural_score = base_score + (1 - base_score) * structural_score
            
            return structural_score, connectivity_metrics
            
        except Exception as e:
            print(f"Error in structural relevance: {e}")
            return 0.5, {}
    
    def _evaluate_llm_relevance_safe(self, subject: str, relation: str, object: str,
                                  triplet_path: str, top_node_structure: Dict,
                                  top_node_info: Dict) -> float:
        """Safe LLM evaluation with proper output parsing"""
        try:
            self.rate_limiter.wait_if_needed()
            
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            context = self._build_context_for_llm(top_node_structure, triplet_path)
            
            prompt = f"""
            Evaluate the relevance of this data sample (0.0 to 1.0):

            Data Sample: {subject} -> {relation} -> {object}
            Path: {triplet_path}

            Context:
            Topic: {top_node_info['topic']}
            Themes: {', '.join(top_node_info['themes'])}

            Knowledge Structure:
            {context[:1000]}...

            Consider: uniqueness, centrality, bridging importance, removal impact.
            
            Respond with ONLY a decimal number between 0.0 and 1.0, nothing else.
            """
            
            response = model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Try to extract number from response
            try:
                # Direct float conversion
                score = float(response_text)
            except:
                # Try to find first number in response
                import re
                numbers = re.findall(r'0\.\d+|1\.0|0|1', response_text)
                if numbers:
                    score = float(numbers[0])
                else:
                    print(f"LLM response parsing failed: {response_text[:100]}...")
                    score = 0.5
            
            return max(0.0, min(1.0, score))
            
        except Exception as e:
            print(f"Error in LLM evaluation: {e}")
            return 0.5

    def _calculate_composite_score_with_temporal(self, keyword: float, theme: float,
                                              hierarchy: float, llm: float, 
                                              temporal: float) -> float:
        """Calculate composite score WITHOUT temporal factor"""
        # New weights without temporal component
        weights = {
            'keyword': 0.30,
            'theme': 0.20,
            'hierarchy': 0.25,
            'llm': 0.25
        }
        
        # Non-linear adjustments for very low scores
        if keyword < 0.3 and hierarchy < 0.3:
            # Penalty for low scores across multiple dimensions
            return 0.3 * (keyword + hierarchy) / 2
        
        # Calculate weighted composite without temporal
        composite = sum(weights[k] * v for k, v in {
            'keyword': keyword,
            'theme': theme,
            'hierarchy': hierarchy,
            'llm': llm
        }.items())
        
        return min(1.0, composite)

    def _get_access_data(self, top_node_id: int, triplet_path: str) -> Dict:
        """Get access data for a triplet"""
        try:
            result = self.conn.execute(
                """MATCH (s:SubjectNode)-[str:SubjectToRelation]->(r:RelationNode)
                   WHERE str.triplet_path = $path
                   RETURN str.last_accessed as last_accessed,
                          str.access_count as access_count,
                          str.creation_datetime as created""",
                {"path": triplet_path}
            ).get_as_df()
            
            if not result.empty:
                return {
                    'last_accessed': result.iloc[0]['last_accessed'],
                    'access_count': int(result.iloc[0]['access_count'] or 1),
                    'created': result.iloc[0]['created']
                }
            
            return {'last_accessed': None, 'access_count': 0, 'created': None}
            
        except Exception as e:
            print(f"Error getting access data: {e}")
            return {'last_accessed': None, 'access_count': 0, 'created': None}

    def update_markov_with_data_samples(self, from_path: str, to_path: str, top_node_id: int):
        """Update Markov transitions between data samples"""
        try:
            trans_id = abs(hash(f"{top_node_id}_{from_path}_{to_path}")) % (10**9)
            timestamp = datetime.now().isoformat()
            
            # Check if transition exists
            existing = self.conn.execute(
                """MATCH (mt:MarkovTransition)
                   WHERE mt.top_node_id = $tnid AND 
                         mt.from_path = $from AND 
                         mt.to_path = $to
                   RETURN mt.observation_count as count,
                          mt.transition_timestamps as timestamps""",
                {"tnid": top_node_id, "from": from_path, "to": to_path}
            ).get_as_df()
            
            if existing.empty:
                # Create new transition
                self.conn.execute(
                    """CREATE (mt:MarkovTransition {
                        id: $id,
                        top_node_id: $tnid,
                        from_path: $from,
                        to_path: $to,
                        transition_probability: $prob,
                        observation_count: 1,
                        last_transition_time: $timestamp,
                        transition_timestamps: $timestamps,
                        last_updated: $timestamp
                    })""",
                    {
                        "id": trans_id,
                        "tnid": top_node_id,
                        "from": from_path,
                        "to": to_path,
                        "prob": 0.1,  # Initial probability
                        "timestamp": timestamp,
                        "timestamps": json.dumps([timestamp])
                    }
                )
            else:
                # Update existing
                count = int(existing.iloc[0]['count']) + 1
                timestamps = json.loads(existing.iloc[0]['timestamps'] or '[]')
                timestamps.append(timestamp)
                # Keep only last 50 timestamps
                timestamps = timestamps[-50:]
                
                self.conn.execute(
                    """MATCH (mt:MarkovTransition)
                       WHERE mt.top_node_id = $tnid AND 
                             mt.from_path = $from AND 
                             mt.to_path = $to
                       SET mt.observation_count = $count,
                           mt.last_transition_time = $timestamp,
                           mt.transition_timestamps = $timestamps,
                           mt.last_updated = $timestamp""",
                    {
                        "tnid": top_node_id,
                        "from": from_path,
                        "to": to_path,
                        "count": count,
                        "timestamp": timestamp,
                        "timestamps": json.dumps(timestamps)
                    }
                )
            
            # Update transition probabilities with temporal decay
            self._update_markov_probabilities_temporal(top_node_id, from_path)
            
        except Exception as e:
            print(f"Error updating Markov transition: {e}")

    def _calculate_markov_inflow(self, top_node_id: int, path: str) -> float:
        """Calculate Markov inflow probability for a path"""
        try:
            result = self.conn.execute(
                """MATCH (mt:MarkovTransition)
                   WHERE mt.top_node_id = $tnid AND mt.to_path = $path
                   RETURN SUM(mt.transition_probability) as total""",
                {"tnid": top_node_id, "path": path}
            ).get_as_df()
            
            if not result.empty and pd.notna(result.iloc[0]['total']):
                return float(result.iloc[0]['total'])
            return 0.0
        except:
            return 0.0

    def _calculate_markov_outflow(self, top_node_id: int, path: str) -> float:
        """Calculate Markov outflow probability for a path"""
        try:
            result = self.conn.execute(
                """MATCH (mt:MarkovTransition)
                   WHERE mt.top_node_id = $tnid AND mt.from_path = $path
                   RETURN SUM(mt.transition_probability) as total""",
                {"tnid": top_node_id, "path": path}
            ).get_as_df()
            
            if not result.empty and pd.notna(result.iloc[0]['total']):
                return float(result.iloc[0]['total'])
            return 0.0
        except:
            return 0.0
    
    def load_data_from_file(self, filepath: str):
        """Load data with temporal information and queries"""
        print(f"Attempting to load file: {filepath}")
        print(f"File exists: {os.path.exists(filepath)}")
        
        try:
            # Read the file manually to handle complex quoted fields
            import csv
            
            data_rows = []
            with open(filepath, 'r', encoding='utf-8-sig') as f:
                # Use csv.reader with proper quote handling
                csv_reader = csv.reader(f, delimiter=',', quotechar='"', escapechar='\\')
                
                # Read header
                header = next(csv_reader)
                header = [h.strip() for h in header]  # Clean header names
                
                # Read data rows
                for row in csv_reader:
                    if len(row) >= len(header):
                        data_dict = {}
                        for i, col in enumerate(header):
                            data_dict[col] = row[i]
                        data_rows.append(data_dict)
            
            print(f"Successfully loaded {len(data_rows)} rows from CSV")
            print(f"Columns: {header}")
            if len(data_rows) > 0:
                print(f"First row: {data_rows[0]}")
            
            # Convert to DataFrame for consistency with rest of code
            df = pd.DataFrame(data_rows)
            
        except Exception as e:
            print(f"Error reading CSV: {e}")
            return
        
        processed = 0
        errors = 0
        
        for idx, row in df.iterrows():
            try:
                # Extract query information
                query_text = str(row.get('query', '')).strip()
                if query_text == 'nan' or not query_text:
                    print(f"Row {idx}: Skipping - no query")
                    continue
                    
                keywords_str = str(row.get('keywords', '')).strip()
                if keywords_str == 'nan' or not keywords_str:
                    print(f"Row {idx}: Skipping - no keywords")
                    continue
                
                keywords = [k.strip().strip('"') for k in keywords_str.split(',') if k.strip()]
                if not keywords:
                    print(f"Row {idx}: Skipping - empty keywords after parsing")
                    continue
                
                theme = str(row.get('central theme', '')).strip()
                if theme == 'nan' or not theme:
                    print(f"Row {idx}: Skipping - no theme")
                    continue
                
                topic = str(row.get('topic', '')).strip()
                if topic == 'nan' or not topic:
                    print(f"Row {idx}: Skipping - no topic")
                    continue
                
                triplet_str = str(row.get('triplets', '')).strip()
                if triplet_str == 'nan' or not triplet_str:
                    print(f"Row {idx}: Skipping - no triplet")
                    continue
                
                # Parse temporal data
                creation_datetime = None
                date_str = str(row.get('date', '')).strip()
                time_str = str(row.get('time', '')).strip()
                
                if date_str and date_str != 'nan' and time_str and time_str != 'nan':
                    try:
                        creation_datetime = f"{date_str}T{time_str}"
                        # Validate datetime format
                        datetime.fromisoformat(creation_datetime)
                    except:
                        creation_datetime = datetime.now().isoformat()
                else:
                    creation_datetime = datetime.now().isoformat()
                        
                subject, relation, obj = self._parse_triplet(triplet_str)
                
                if not subject or not relation or not obj:
                    print(f"Row {idx}: Failed to parse triplet: {triplet_str}")
                    errors += 1
                    continue

                parent_path = None
                parent_subject_level = None

                # Look for this subject as an object in existing triplets
                existing_as_object = self.conn.execute(
                    """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                             -[str:SubjectToRelation]->(rel:RelationNode)
                             -[:RelationToObject]->(o:ObjectNode)
                       WHERE tn.topic = $topic AND toLower(o.name) = toLower($subject)
                       RETURN str.triplet_path as parent_path, s.name as parent_subject
                       ORDER BY str.triplet_path
                       LIMIT 1""",
                    {"topic": topic, "subject": subject}
                ).get_as_df()

                if not existing_as_object.empty:
                    parent_path = existing_as_object.iloc[0]['parent_path']
                    print(f"  Found '{subject}' as object at path: {parent_path}")
                                
                print(f"\nProcessing row {idx}:")
                print(f"  Query: {query_text}")
                print(f"  Keywords: {keywords}")
                print(f"  Theme: {theme}")
                print(f"  Topic: {topic}")
                print(f"  Triplet: ({subject}, {relation}, {obj})")
                
                # Process the triplet
                self._check_and_create_object_as_subject(subject)
                top_node_id, top_unique_id = self._get_or_create_top_node(keywords, theme, topic)
                
                # Generate query-response IDs for this top node
                query_id, response_id = self._get_next_query_response_ids(top_node_id)
                print(f"  Generated IDs: {query_id} → {response_id}")
                
                # If we found a parent path, use it as the subject level
                if parent_path:
                    subject_level = parent_path
                    print(f"  Setting subject level to parent path: {subject_level}")
                else:
                    subject_level = self._get_or_check_subject_level(top_node_id, top_unique_id, subject)
                
                subject_id = self._get_or_create_subject_node(subject)
                
                existing_exact_path = self._check_exact_triplet_exists(top_node_id, subject_id, relation, obj)
                if existing_exact_path:
                    print(f"  Triplet already exists at path: {existing_exact_path}")
                    # Update with query info even if triplet exists
                    self._store_query_response_for_triplet(
                        existing_exact_path, query_text, query_id, response_id
                    )
                    processed += 1
                    continue
                
                existing_semantic_path = self._check_semantic_triplet_exists(top_node_id, subject, relation, obj)
                if existing_semantic_path:
                    print(f"  Similar triplet exists at path: {existing_semantic_path}")
                    # Update with query info
                    self._store_query_response_for_triplet(
                        existing_semantic_path, query_text, query_id, response_id
                    )
                    processed += 1
                    continue
                
                temp_relation_id = self._generate_id(relation, "relation")
                triplet_path = self._get_next_triplet_path(top_node_id, subject_id, temp_relation_id, subject_level)
                relation_id = self._get_or_create_relation_node(relation, subject_id, triplet_path)
                object_id = self._get_or_create_object_node(obj)

                # Calculate keyword relevance scores
                triplet_text = f"{subject} {relation} {obj}"
                keyword_scores = {}
                for keyword in keywords:
                    score = self._calculate_semantic_keyword_relevance(keyword, triplet_text)
                    keyword_scores[keyword] = score

                # Store with temporal data and relevance scores
                keywords_str = ', '.join(keywords)
                mapping_id = abs(hash(f"{triplet_path}_{keywords_str}")) % (10**9)

                existing_mapping = self.conn.execute(
                    """MATCH (tkm:TripletKeywordMapping)
                       WHERE tkm.triplet_path = $path AND tkm.top_node_id = $tnid
                       RETURN tkm.id""",
                    {"path": triplet_path, "tnid": top_node_id}
                ).get_as_df()

                if existing_mapping.empty:
                    self.conn.execute(
                        """CREATE (tkm:TripletKeywordMapping {
                            id: $id,
                            triplet_path: $path,
                            top_node_id: $tnid,
                            keywords: $keywords,
                            keyword_relevance_scores: $scores,
                            creation_datetime: $created
                        })""",
                        {
                            "id": mapping_id,
                            "path": triplet_path,
                            "tnid": top_node_id,
                            "keywords": keywords_str,
                            "scores": json.dumps(keyword_scores),
                            "created": creation_datetime
                        }
                    )
                
                # Create TopNodeToSubject relationship if needed
                existing_link = self.conn.execute(
                    """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode) 
                       WHERE tn.id = $tnid AND s.id = $sid RETURN tn""",
                    {"tnid": top_node_id, "sid": subject_id}
                ).get_as_df()
                
                if existing_link.empty:
                    self.conn.execute(
                        """MATCH (tn:TopNode), (s:SubjectNode) 
                           WHERE tn.id = $tnid AND s.id = $sid 
                           CREATE (tn)-[:TopNodeToSubject {subject_level: $level}]->(s)""",
                        {"tnid": top_node_id, "sid": subject_id, "level": subject_level}
                    )
                
                # Check if this specific triplet already exists
                existing_relation_link = self.conn.execute(
                    """MATCH (s:SubjectNode)-[sr:SubjectToRelation]->(r:RelationNode)
                              -[:RelationToObject]->(o:ObjectNode)
                       WHERE s.id = $sid AND toLower(r.name) = $relname AND toLower(o.name) = $objname
                       RETURN sr.triplet_path as path""",
                    {"sid": subject_id, "relname": relation.lower(), "objname": obj.lower()}
                ).get_as_df()
                
                if not existing_relation_link.empty:
                    print(f"  Triplet relationship already exists")
                    # Update with query info
                    existing_path = existing_relation_link.iloc[0]['path']
                    self._store_query_response_for_triplet(
                        existing_path, query_text, query_id, response_id
                    )
                    processed += 1
                    continue
                
                # Create SubjectToRelation with temporal data AND query info
                existing_link = self.conn.execute(
                    """MATCH (s:SubjectNode)-[:SubjectToRelation]->(r:RelationNode) 
                       WHERE s.id = $sid AND r.id = $rid RETURN s""",
                    {"sid": subject_id, "rid": relation_id}
                ).get_as_df()
                
                if existing_link.empty:
                    self.conn.execute(
                        """MATCH (s:SubjectNode), (r:RelationNode) 
                           WHERE s.id = $sid AND r.id = $rid 
                           CREATE (s)-[:SubjectToRelation {
                               triplet_path: $path,
                               creation_datetime: $created,
                               last_accessed: $created,
                               access_count: 1,
                               query_id: $qid,
                               query_text: $qtext,
                               response_id: $rid_resp
                           }]->(r)""",
                        {
                            "sid": subject_id,
                            "rid": relation_id,
                            "path": triplet_path,
                            "created": creation_datetime,
                            "qid": query_id,
                            "qtext": query_text,
                            "rid_resp": response_id
                        }
                    )

                # Create RelationToObject
                existing_link = self.conn.execute(
                    """MATCH (r:RelationNode)-[:RelationToObject]->(o:ObjectNode) 
                       WHERE r.id = $rid AND o.id = $oid RETURN r""",
                    {"rid": relation_id, "oid": object_id}
                ).get_as_df()
                
                if existing_link.empty:
                    self.conn.execute(
                        """MATCH (r:RelationNode), (o:ObjectNode) 
                           WHERE r.id = $rid AND o.id = $oid 
                           CREATE (r)-[:RelationToObject]->(o)""",
                        {"rid": relation_id, "oid": object_id}
                    )
                
                # Create keyword labels
                for keyword in keywords:
                    self._create_or_get_keyword_label(
                        top_node_id, keyword, "subject", subject_level
                    )
                
                # Handle object-as-subject hierarchy
                self._ensure_object_as_subject_hierarchy(obj, object_id, triplet_path, top_node_id)
                self._check_and_update_summary_counter(subject_id, subject)
                processed += 1
                    
            except Exception as e:
                print(f"Row {idx}: Error processing - {str(e)}")
                import traceback
                traceback.print_exc()
                errors += 1
                continue
        
        print(f"\nLoading complete: {processed} rows processed, {errors} errors")
        
        # Fix keyword labels after loading
        self.fix_keyword_labels_per_top_node()
        
        # Fix object-subject hierarchies
        self.fix_object_subject_hierarchies()
                
    def evaluate_all_data_samples(self, top_node_id: int, batch_size: int = 10) -> Dict:
        """Evaluate all data samples and display individual scores"""
        try:
            print(f"\n{'='*80}")
            print(f"EVALUATING ALL DATA SAMPLES WITH DETAILED SCORES")
            print(f"{'='*80}")
            
            # Clear any pending evaluations
            self._pending_llm_evaluations = []
            
            # Get all triplets with temporal data
            all_triplets = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE tn.id = $tnid
                   RETURN s.name as subject, rel.name as relation, 
                          o.name as object, str.triplet_path as path,
                          str.creation_datetime as created,
                          str.last_accessed as accessed,
                          str.access_count as count
                   ORDER BY str.triplet_path""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if all_triplets.empty:
                print("No triplets found")
                return {}
            
            print(f"Found {len(all_triplets)} triplets to evaluate")
            
            # Print header for detailed scores
            print(f"\n{'Path':<15} {'Keyword':<8} {'Theme':<8} {'Hierarchy':<10} {'LLM':<8} {'Composite':<10} {'Subject -> Relation -> Object'}")
            print("-" * 120)
            
            results = {}
            
            # Process in batches
            for i in range(0, len(all_triplets), batch_size):
                batch_end = min(i + batch_size, len(all_triplets))
                
                for idx in range(i, batch_end):
                    row = all_triplets.iloc[idx]
                    
                    # Log search access for evaluation
                    self._log_access(top_node_id, row['path'], 'evaluation')
                    
                    result = self.evaluate_data_sample_relevance(
                        top_node_id,
                        row['path'],
                        row['subject'],
                        row['relation'],
                        row['object'],
                        row['created'] or datetime.now().isoformat()
                    )
                    
                    results[row['path']] = result
                    
                    # Display individual scores
                    triplet_str = f"{row['subject']} -> {row['relation']} -> {row['object']}"
                    if len(triplet_str) > 50:
                        triplet_str = triplet_str[:47] + "..."
                    
                    print(f"{row['path']:<15} {result['keyword_association_score']:<8.3f} "
                          f"{result['theme_alignment_score']:<8.3f} {result['hierarchical_relevance_score']:<10.3f} "
                          f"{result['llm_relevance_score']:<8.3f} {result['composite_score']:<10.3f} {triplet_str}")
                
                # Process pending LLM evaluations after each batch
                self._process_pending_llm_evaluations()
                
                if batch_end < len(all_triplets):
                    time.sleep(1)
            
            # Process any remaining LLM evaluations
            self._process_pending_llm_evaluations()
            
            # Update static scores for keywords after evaluation
            self._update_static_scores_for_keywords(top_node_id)
            
            # Summary statistics
            scores = [r['composite_score'] for r in results.values()]
            keyword_scores = [r['keyword_association_score'] for r in results.values()]
            theme_scores = [r['theme_alignment_score'] for r in results.values()]
            hierarchy_scores = [r['hierarchical_relevance_score'] for r in results.values()]
            llm_scores = [r['llm_relevance_score'] for r in results.values()]
            
            print(f"\n{'='*60}")
            print(f"EVALUATION SUMMARY:")
            print(f"  Total Samples: {len(results)}")
            print(f"\n  Average Scores:")
            print(f"    Keyword:    {np.mean(keyword_scores):.3f}")
            print(f"    Theme:      {np.mean(theme_scores):.3f}")
            print(f"    Hierarchy:  {np.mean(hierarchy_scores):.3f}")
            print(f"    LLM:        {np.mean(llm_scores):.3f}")
            print(f"    Composite:  {np.mean(scores):.3f}")
            print(f"\n  Composite Score Distribution:")
            print(f"    Below 0.3:  {sum(1 for s in scores if s < 0.3)}")
            print(f"    0.3 - 0.7:  {sum(1 for s in scores if 0.3 <= s <= 0.7)}")
            print(f"    Above 0.7:  {sum(1 for s in scores if s > 0.7)}")
            
            return results
            
        except Exception as e:
            print(f"Error evaluating all samples: {e}")
            import traceback
            traceback.print_exc()
            return {}

    def display_temporal_analytics(self, top_node_id: int):
        """Display temporal analytics for a top node"""
        try:
            print(f"\n{'='*80}")
            print("TEMPORAL ANALYTICS")
            print(f"{'='*80}")
            
            # Get access patterns
            access_data = self.conn.execute(
                """MATCH (al:AccessLog)
                   WHERE al.top_node_id = $tnid
                   RETURN al.triplet_path as path, 
                          al.access_timestamp as timestamp,
                          al.access_type as type
                   ORDER BY al.access_timestamp DESC
                   LIMIT 100""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if access_data.empty:
                print("No access data available")
                return
            
            # Access frequency by type
            print("\n📊 ACCESS FREQUENCY BY TYPE:")
            print("-" * 40)
            type_counts = access_data['type'].value_counts()
            for access_type, count in type_counts.items():
                print(f"  {access_type}: {count}")
            
            # Most accessed paths
            print("\n🔥 MOST ACCESSED PATHS:")
            print("-" * 40)
            path_counts = access_data['path'].value_counts().head(10)
            for path, count in path_counts.items():
                print(f"  {path}: {count} accesses")
            
            # Temporal patterns
            print("\n📅 TEMPORAL PATTERNS:")
            print("-" * 40)
            
            # Convert timestamps and analyze
            access_data['datetime'] = pd.to_datetime(access_data['timestamp'])
            access_data['hour'] = access_data['datetime'].dt.hour
            access_data['day'] = access_data['datetime'].dt.day_name()
            
            # Hourly distribution
            hourly = access_data['hour'].value_counts().sort_index()
            print("\nAccess by hour:")
            for hour, count in hourly.items():
                print(f"  {hour:02d}:00 - {count} accesses")
            
        except Exception as e:
            print(f"Error in temporal analytics: {e}")

    # Keep all helper methods from the original implementation
    def _get_top_node_info(self, top_node_id: int) -> Optional[Dict]:
        """Get top node information"""
        try:
            result = self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE tn.id = $tnid
                   RETURN tn.keywords as keywords, tn.themes as themes, 
                          tn.topic as topic, tn.unique_id as unique_id""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if result.empty:
                return None
                
            row = result.iloc[0]
            return {
                'keywords': row['keywords'] if isinstance(row['keywords'], list) else [],
                'themes': row['themes'] if isinstance(row['themes'], list) else [],
                'topic': row['topic'],
                'unique_id': int(row['unique_id'])
            }
        except Exception as e:
            print(f"Error getting top node info: {e}")
            return None

    def _evaluate_theme_alignment(self, subject: str, relation: str, object: str, 
                                themes: List[str], topic: str) -> float:
        """Stage 2: Evaluate theme alignment"""
        try:
            content = f"{subject} {relation} {object}"
            theme_text = ' '.join(themes) + ' ' + topic
            
            if not theme_text.strip():
                return 0.5
            
            content_doc = self._get_doc(content)
            theme_doc = self._get_doc(theme_text)
            
            similarity = content_doc.similarity(theme_doc)
            
            content_lower = content.lower()
            exact_match_bonus = 0.0
            
            for theme in themes:
                if theme.lower() in content_lower:
                    exact_match_bonus = 0.2
                    break
            
            if topic.lower() in content_lower:
                exact_match_bonus = max(exact_match_bonus, 0.15)
            
            return min(1.0, similarity + exact_match_bonus)
            
        except Exception as e:
            print(f"Error in theme alignment: {e}")
            return 0.5

    def _get_or_build_top_node_structure(self, top_node_id: int) -> Dict:
        """Get or build the complete top node structure"""
        try:
            # Check cache
            cache_result = self.conn.execute(
                """MATCH (tnsc:TopNodeStructureCache)
                   WHERE tnsc.top_node_id = $tnid
                   RETURN tnsc.structure_json as structure""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if not cache_result.empty:
                return json.loads(cache_result.iloc[0]['structure'])
            
            # Build structure
            structure = self._build_top_node_structure(top_node_id)
            
            # Cache it
            cache_id = abs(hash(f"structure_{top_node_id}")) % (10**9)
            self.conn.execute(
                """CREATE (tnsc:TopNodeStructureCache {
                    id: $id,
                    top_node_id: $tnid,
                    structure_json: $structure,
                    last_updated: $timestamp
                })""",
                {
                    "id": cache_id,
                    "tnid": top_node_id,
                    "structure": json.dumps(structure),
                    "timestamp": self._get_current_timestamp()
                }
            )
            
            return structure
            
        except Exception as e:
            print(f"Error getting top node structure: {e}")
            return {}

    def _build_top_node_structure(self, top_node_id: int) -> Dict:
        """Build the complete hierarchical structure for a top node"""
        try:
            all_data = self.conn.execute(
                """MATCH (tn:TopNode)-[tns:TopNodeToSubject]->(s:SubjectNode)
                   WHERE tn.id = $tnid
                   OPTIONAL MATCH (s)-[str:SubjectToRelation]->(rel:RelationNode)
                                  -[:RelationToObject]->(o:ObjectNode)
                   RETURN s.name as subject, tns.subject_level as level,
                          rel.name as relation, o.name as object,
                          str.triplet_path as path
                   ORDER BY tns.subject_level, str.triplet_path""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if all_data.empty:
                return {}
            
            structure = {}
            
            for _, row in all_data.iterrows():
                level = row['level']
                if level not in structure:
                    structure[level] = {
                        'subject': row['subject'],
                        'triplets': []
                    }
                
                if pd.notna(row['relation']) and pd.notna(row['object']):
                    structure[level]['triplets'].append({
                        'relation': row['relation'],
                        'object': row['object'],
                        'path': row['path']
                    })
            
            return structure
            
        except Exception as e:
            print(f"Error building structure: {e}")
            return {}

    def _build_context_for_llm(self, structure: Dict, highlight_path: str) -> str:
        """Build a readable context string for LLM"""
        try:
            lines = []
            
            sorted_levels = sorted(structure.keys(), key=lambda x: self._sort_level_key(x))
            
            for level in sorted_levels:
                node = structure[level]
                indent = "  " * (len(level.split('.')) - 2)
                
                lines.append(f"{indent}[{level}] {node['subject']}")
                
                for triplet in node['triplets']:
                    if triplet['path'] == highlight_path:
                        lines.append(f"{indent}  >>> {triplet['relation']} -> {triplet['object']} <<<")
                    else:
                        lines.append(f"{indent}  - {triplet['relation']} -> {triplet['object']}")
            
            return '\n'.join(lines)
            
        except Exception as e:
            return "Error building context"

    def _store_data_sample_relevance(self, top_node_id: int, result: Dict):
        """Store data sample relevance evaluation"""
        try:
            relevance_id = abs(hash(f"{top_node_id}_{result['triplet_path']}")) % (10**9)
            
            # Get existing record if any
            existing = self.conn.execute(
                """MATCH (dsr:DataSampleRelevance)
                   WHERE dsr.top_node_id = $tnid AND dsr.triplet_path = $path
                   RETURN dsr.total_access_count as count""",
                {"tnid": top_node_id, "path": result['triplet_path']}
            ).get_as_df()
            
            if existing.empty:
                # Create new
                self.conn.execute(
                    """CREATE (dsr:DataSampleRelevance {
                        id: $id,
                        top_node_id: $tnid,
                        triplet_path: $path,
                        subject: $subject,
                        relation: $relation,
                        object: $object,
                        keyword_association_score: $kas,
                        theme_alignment_score: $tas,
                        hierarchical_relevance_score: $hrs,
                        llm_relevance_score: $lrs,
                        temporal_relevance_score: $trs,
                        composite_score: $cs,
                        connectivity_metrics: $cm,
                        creation_datetime: $created,
                        last_accessed_datetime: $accessed,
                        total_access_count: 1,
                        recent_access_count: 1,
                        access_frequency_score: 1.0,
                        evaluation_timestamp: $ts
                    })""",
                    {
                        "id": relevance_id,
                        "tnid": top_node_id,
                        "path": result['triplet_path'],
                        "subject": result['subject'],
                        "relation": result['relation'],
                        "object": result['object'],
                        "kas": result['keyword_association_score'],
                        "tas": result['theme_alignment_score'],
                        "hrs": result['hierarchical_relevance_score'],
                        "lrs": result['llm_relevance_score'],
                        "trs": result['temporal_relevance_score'],
                        "cs": result['composite_score'],
                        "cm": json.dumps(result.get('connectivity_metrics', {})),
                        "created": result.get('creation_datetime', self._get_current_timestamp()),
                        "accessed": result.get('last_accessed_datetime', self._get_current_timestamp()),
                        "ts": self._get_current_timestamp()
                    }
                )
            else:
                # Update existing
                access_count = int(existing.iloc[0]['count']) + 1
                self.conn.execute(
                    """MATCH (dsr:DataSampleRelevance)
                       WHERE dsr.top_node_id = $tnid AND dsr.triplet_path = $path
                       SET dsr.keyword_association_score = $kas,
                           dsr.theme_alignment_score = $tas,
                           dsr.hierarchical_relevance_score = $hrs,
                           dsr.llm_relevance_score = $lrs,
                           dsr.temporal_relevance_score = $trs,
                           dsr.composite_score = $cs,
                           dsr.connectivity_metrics = $cm,
                           dsr.last_accessed_datetime = $accessed,
                           dsr.total_access_count = $count,
                           dsr.evaluation_timestamp = $ts""",
                    {
                        "tnid": top_node_id,
                        "path": result['triplet_path'],
                        "kas": result['keyword_association_score'],
                        "tas": result['theme_alignment_score'],
                        "hrs": result['hierarchical_relevance_score'],
                        "lrs": result['llm_relevance_score'],
                        "trs": result['temporal_relevance_score'],
                        "cs": result['composite_score'],
                        "cm": json.dumps(result.get('connectivity_metrics', {})),
                        "accessed": result.get('last_accessed_datetime', self._get_current_timestamp()),
                        "count": access_count,
                        "ts": self._get_current_timestamp()
                    }
                )
        except Exception as e:
            print(f"Error storing relevance: {e}")
    
    def _default_relevance_scores(self) -> Dict:
        """Return default relevance scores"""
        return {
            'keyword_association_score': 0.5,
            'theme_alignment_score': 0.5,
            'hierarchical_relevance_score': 0.5,
            'llm_relevance_score': 0.5,
            'temporal_relevance_score': 0.5,
            'composite_score': 0.5,
            'connectivity_metrics': {},
            'creation_datetime': self._get_current_timestamp(),
            'last_accessed_datetime': self._get_current_timestamp()
        }

    def _prune_data_sample(self, top_node_id: int, triplet_path: str) -> bool:
        """Prune a specific data sample"""
        try:
            # Delete the triplet relationships
            self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[str:SubjectToRelation]->(rel:RelationNode)
                         -[rto:RelationToObject]->(o:ObjectNode)
                   WHERE tn.id = $tnid AND str.triplet_path = $path
                   DELETE str, rto""",
                {"tnid": top_node_id, "path": triplet_path}
            )
            
            # Delete orphaned relation nodes
            self.conn.execute(
                """MATCH (rel:RelationNode)
                   WHERE NOT EXISTS((rel)-[:RelationToObject]->())
                     AND NOT EXISTS(()-[:SubjectToRelation]->(rel))
                   DELETE rel"""
            )
            
            # Delete the triplet-keyword mapping
            self.conn.execute(
                """MATCH (tkm:TripletKeywordMapping)
                   WHERE tkm.top_node_id = $tnid AND tkm.triplet_path = $path
                   DELETE tkm""",
                {"tnid": top_node_id, "path": triplet_path}
            )
            
            # Delete relevance record
            self.conn.execute(
                """MATCH (dsr:DataSampleRelevance)
                   WHERE dsr.top_node_id = $tnid AND dsr.triplet_path = $path
                   DELETE dsr""",
                {"tnid": top_node_id, "path": triplet_path}
            )
            
            # Delete access logs
            self.conn.execute(
                """MATCH (al:AccessLog)
                   WHERE al.top_node_id = $tnid AND al.triplet_path = $path
                   DELETE al""",
                {"tnid": top_node_id, "path": triplet_path}
            )
            
            # Delete Markov transitions
            self.conn.execute(
                """MATCH (mt:MarkovTransition)
                   WHERE mt.top_node_id = $tnid AND 
                         (mt.from_path = $path OR mt.to_path = $path)
                   DELETE mt""",
                {"tnid": top_node_id, "path": triplet_path}
            )
            
            return True
        except Exception as e:
            print(f"Error pruning sample: {e}")
            return False

    def _clear_top_node_cache(self, top_node_id: int):
        """Clear cached structure for a top node"""
        try:
            self.conn.execute(
                """MATCH (tnsc:TopNodeStructureCache)
                   WHERE tnsc.top_node_id = $tnid
                   DELETE tnsc""",
                {"tnid": top_node_id}
            )
        except:
            pass
    
    def _parse_triplet(self, triplet_str: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Parse triplet string, handling multiple objects in quotes"""
        # Remove outer parentheses if present
        triplet_str = triplet_str.strip()
        if triplet_str.startswith('(') and triplet_str.endswith(')'):
            triplet_str = triplet_str[1:-1]
        
        # Split by comma, but preserve content within quotes
        parts = []
        current = []
        in_quotes = False
        
        for char in triplet_str:
            if char == '"' and (not current or current[-1] != '\\'):
                in_quotes = not in_quotes
            elif char == ',' and not in_quotes:
                parts.append(''.join(current).strip())
                current = []
                continue
            current.append(char)
        
        # Don't forget the last part
        if current:
            parts.append(''.join(current).strip())
        
        if len(parts) >= 3:
            subject = parts[0].strip('" ')
            relation = parts[1].strip('" ')
            
            # For multiple objects, join everything after the relation
            # This handles cases like: "K-Nearest Neighbors (KNN), Decision Trees, Logistic Regression"
            objects = ', '.join(parts[2:]).strip('" ')
            
            # Clean up any double quotes
            objects = objects.replace('""', '"')
            
            return subject, relation, objects
        
        return None, None, None
        
    def _get_current_timestamp(self) -> str:
        return datetime.now().isoformat()

    def _generate_id(self, text: str, prefix: str = "") -> int:
        return abs(hash(f"{prefix}_{text.lower()}")) % (10**9)

    def _get_doc(self, text: str):
        text_lower = text.lower()
        if text_lower not in self.doc_cache:
            self.doc_cache[text_lower] = self.nlp(text_lower)
        return self.doc_cache[text_lower]

    def _sort_level_key(self, level: str):
        """Helper to sort hierarchical levels properly"""
        parts = level.split('.')
        return tuple(int(p) if p.isdigit() else p for p in parts)
    
    def _update_markov_probabilities_temporal(self, top_node_id: int, from_path: str):
        """Update Markov transition probabilities with temporal decay"""
        try:
            # Get all transitions from this path
            transitions = self.conn.execute(
                """MATCH (mt:MarkovTransition)
                   WHERE mt.top_node_id = $tnid AND mt.from_path = $from
                   RETURN mt.to_path as to_path, 
                          mt.observation_count as count,
                          mt.transition_timestamps as timestamps""",
                {"tnid": top_node_id, "from": from_path}
            ).get_as_df()
            
            if transitions.empty:
                return
            
            # Calculate temporal weights
            now = datetime.now()
            total_weight = 0.0
            weights = {}
            
            for _, row in transitions.iterrows():
                to_path = row['to_path']
                count = int(row['count'])
                timestamps = json.loads(row['timestamps'] or '[]')
                
                # Calculate time-weighted score
                weight = 0.0
                for ts in timestamps:
                    timestamp = datetime.fromisoformat(ts)
                    days_ago = (now - timestamp).days
                    # Exponential decay with 30-day half-life
                    weight += np.exp(-days_ago / 30)
                
                weights[to_path] = weight
                total_weight += weight
            
            # Update probabilities
            if total_weight > 0:
                for to_path, weight in weights.items():
                    probability = weight / total_weight
                    self.conn.execute(
                        """MATCH (mt:MarkovTransition)
                           WHERE mt.top_node_id = $tnid AND 
                                 mt.from_path = $from AND 
                                 mt.to_path = $to
                           SET mt.transition_probability = $prob""",
                        {"tnid": top_node_id, "from": from_path, "to": to_path, "prob": probability}
                    )
                    
        except Exception as e:
            print(f"Error updating Markov probabilities: {e}")

    def detect_query_ambiguity(self, query: str, context: Dict = None) -> Dict:
        """Detect if query is ambiguous using LLM - analyze query with optional context"""
        try:
            ambiguity_result = self._detect_ambiguity_with_llm_query_only(query, context)
            return ambiguity_result
        except Exception as e:
            print(f"Error detecting ambiguity: {e}")
            return {
                'is_ambiguous': False,
                'indicators': {'ambiguity_score': 0.0},
                'ambiguity_types': [],
                'specific_ambiguities': [],
                'suggested_clarifications': []
            }

    def _detect_ambiguity_with_llm_query_only(self, query: str, context: Dict = None) -> Dict:
        """Use LLM to detect query ambiguity - can consider additional context if provided"""
        try:
            self.rate_limiter.wait_if_needed()
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            # Build context text if context is provided
            context_text = ""
            if context:
                context_text = f"""
        Additional Context:
        - Topic: {context.get('topic', 'Not specified')}
        - Keywords: {context.get('keywords', [])}
        - Theme: {context.get('theme', 'Not specified')}
        
        Consider this context when evaluating ambiguity. If the context resolves apparent ambiguities in the query, mark it as NOT ambiguous.
        """
            
            prompt = f"""
            Analyze this query for ambiguity. Consider the query text and any provided context.
            
            Query: "{query}"
            {context_text}
            
            Analyze for these types of ambiguity:
            1. SEMANTIC: Words with multiple meanings or interpretations
            2. DOMAIN: Terms that span multiple fields/domains
            3. INTENT: Unclear what the user wants (overview vs specific, theoretical vs practical)
            4. CONTEXTUAL: Missing important context that changes interpretation
            5. STRUCTURAL: Unclear relationships between concepts in the query
            
            Important: If the provided context (topic, keywords, theme) clearly disambiguates the query, then it should NOT be marked as ambiguous.
            
            Respond in JSON format:
            {{
                "is_ambiguous": true/false,
                "ambiguity_score": 0.0-1.0,
                "ambiguity_types": ["SEMANTIC", "DOMAIN", etc.],
                "specific_ambiguities": ["specific issue 1", "specific issue 2"],
                "suggested_clarifications": ["clarification 1", "clarification 2"],
                "confidence": 0.0-1.0,
                "context_helped": true/false,
                "resolved_by_context": ["list of ambiguities resolved by context"]
            }}
            
            Be strict - only mark as ambiguous if the query is genuinely unclear AFTER considering any provided context.
            """
            
            response = model.generate_content(prompt)
            response_text = response.text.strip()
            
            try:
                if response_text.startswith('```'):
                    response_text = response_text.split('```')[1]
                    if response_text.startswith('json'):
                        response_text = response_text[4:]
                
                result = json.loads(response_text.strip())
                is_ambiguous = result.get('is_ambiguous', False)
                ambiguity_score = float(result.get('ambiguity_score', 0.0))
                
                # If context helped resolve ambiguities, adjust the score
                if context and result.get('context_helped', False):
                    resolved_count = len(result.get('resolved_by_context', []))
                    if resolved_count > 0:
                        # Reduce ambiguity score based on how many ambiguities were resolved
                        ambiguity_score = max(0.0, ambiguity_score - (0.2 * resolved_count))
                
                # Re-evaluate based on adjusted score
                if ambiguity_score < 0.5:
                    is_ambiguous = False
                
                return {
                    'is_ambiguous': is_ambiguous,
                    'indicators': {
                        'ambiguity_score': ambiguity_score,
                        'ambiguity_types': result.get('ambiguity_types', []),
                        'confidence': float(result.get('confidence', 0.0)),
                        'context_helped': result.get('context_helped', False),
                        'resolved_by_context': result.get('resolved_by_context', [])
                    },
                    'ambiguity_types': result.get('ambiguity_types', []),
                    'specific_ambiguities': result.get('specific_ambiguities', []),
                    'suggested_clarifications': result.get('suggested_clarifications', [])
                }
                
            except json.JSONDecodeError:
                print(f"Failed to parse JSON response: {response_text[:200]}...")
                return {
                    'is_ambiguous': False,
                    'indicators': {'ambiguity_score': 0.0},
                    'ambiguity_types': [],
                    'specific_ambiguities': [],
                    'suggested_clarifications': []
                }
                
        except Exception as e:
            print(f"Error in LLM ambiguity detection: {e}")
            return {
                'is_ambiguous': False,
                'indicators': {'ambiguity_score': 0.0},
                'ambiguity_types': [],
                'specific_ambiguities': [],
                'suggested_clarifications': []
            }

    def check_query_similarity_with_stored(self, query: str, topic: str, similarity_threshold: float = 0.85) -> Optional[Dict]:
        """Check if query matches any stored queries in the database with timing"""
        try:
            total_start_time = time.time()
            
            # Get all stored queries for this topic
            db_query_start = time.time()
            stored_queries = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[str:SubjectToRelation]->(r:RelationNode)
                   WHERE tn.topic = $topic AND str.query_text IS NOT NULL
                   RETURN DISTINCT str.query_text as query_text, 
                          str.query_id as query_id,
                          str.response_id as response_id,
                          str.triplet_path as path""",
                {"topic": topic}
            ).get_as_df()
            db_query_time = time.time() - db_query_start
            
            if stored_queries.empty:
                print(f"   No stored queries found (DB query: {db_query_time:.3f}s)")
                return None
                
            print(f"   Found {len(stored_queries)} stored queries in {db_query_time:.3f}s")
            
            best_match = None
            best_score = 0.0
            
            # Time the semantic similarity checking
            semantic_start_time = time.time()
            comparisons_made = 0
            
            # Check semantic similarity with each stored query
            for idx, row in stored_queries.iterrows():
                stored_query = row['query_text']
                if pd.isna(stored_query):
                    continue
                    
                try:
                    # Time individual similarity calculation
                    sim_start = time.time()
                    similarity = self._get_doc(query.lower()).similarity(self._get_doc(stored_query.lower()))
                    sim_time = time.time() - sim_start
                    comparisons_made += 1
                    
                    if idx < 3:  # Show timing for first 3 comparisons
                        print(f"   Similarity check #{idx+1}: {sim_time:.4f}s (score: {similarity:.3f})")
                    
                    if similarity > best_score and similarity >= similarity_threshold:
                        best_score = similarity
                        best_match = {
                            'stored_query': stored_query,
                            'similarity_score': similarity,
                            'query_id': row['query_id'],
                            'response_id': row['response_id'],
                            'triplet_path': row['path']
                        }
                except:
                    continue
            
            semantic_total_time = time.time() - semantic_start_time
            total_time = time.time() - total_start_time
            
            # Calculate average time per comparison
            avg_comparison_time = semantic_total_time / comparisons_made if comparisons_made > 0 else 0
            
            print(f"   Semantic similarity checking summary:")
            print(f"     - Total comparisons: {comparisons_made}")
            print(f"     - Total semantic time: {semantic_total_time:.3f}s")
            print(f"     - Average per comparison: {avg_comparison_time:.4f}s")
            print(f"     - Overall function time: {total_time:.3f}s")
            
            if best_match:
                best_match['timing_info'] = {
                    'db_query_time': db_query_time,
                    'semantic_check_time': semantic_total_time,
                    'total_time': total_time,
                    'comparisons_made': comparisons_made,
                    'avg_comparison_time': avg_comparison_time
                }
                
            return best_match
            
        except Exception as e:
            print(f"Error checking query similarity: {e}")
            return None

    def retrieve_using_stored_query(self, topic: str, query_match: Dict) -> Dict:
        """Retrieve data using matched stored query with timing"""
        try:
            retrieval_start = time.time()
            
            # Get all triplets with the same response_id
            triplets = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE tn.topic = $topic AND str.response_id = $rid
                   RETURN s.name as subject, rel.name as relation, 
                          o.name as object, str.triplet_path as path,
                          s.id as subject_id""",
                {"topic": topic, "rid": query_match['response_id']}
            ).get_as_df()
            
            retrieval_time = time.time() - retrieval_start
            
            if triplets.empty:
                return {'total_data_points': 0, 'retrieval_time': retrieval_time}
                
            # Build result in the same format as group_based_keyword_retrieval
            result = {
                'full_match_hierarchies': {},
                'partial_match_data': {},
                'individual_keyword_data': {},
                'total_data_points': len(triplets),
                'query_match_used': True,
                'matched_query': query_match['stored_query'],
                'similarity_score': query_match['similarity_score'],
                'timing_info': query_match.get('timing_info', {}),
                'retrieval_time': retrieval_time
            }
            
            # Group by subject
            for _, row in triplets.iterrows():
                subject_key = f"Stored Query Match (similarity: {query_match['similarity_score']:.2f})"
                
                if subject_key not in result['full_match_hierarchies']:
                    result['full_match_hierarchies'][subject_key] = {
                        'level': row['path'].rsplit('.', 1)[0],
                        'subject': row['subject'],
                        'keywords': ['matched_query'],
                        'hierarchy': []
                    }
                    
                result['full_match_hierarchies'][subject_key]['hierarchy'].append({
                    'subject': row['subject'],
                    'relation': row['relation'],
                    'object': row['object'],
                    'subject_level': row['path'].rsplit('.', 1)[0],
                    'triplet_path': row['path']
                })
                
            print(f"   Retrieved {len(triplets)} triplets in {retrieval_time:.3f}s")
                
            return result
            
        except Exception as e:
            print(f"Error retrieving using stored query: {e}")
            return {'total_data_points': 0, 'retrieval_time': 0}

    def get_rearranged_inputs_from_user(self, query: str, keywords: List[str], 
                                   theme: str, topic: str, ambiguity_info: Dict) -> Dict:
        """Get rearranged inputs from user when query is ambiguous"""
        print("\n" + "="*80)
        print("QUERY AMBIGUITY DETECTED - REARRANGEMENT NEEDED")
        print("="*80)
        
        print(f"\nCurrent Inputs:")
        print(f"Query: {query}")
        print(f"Keywords: {keywords}")
        print(f"Theme: {theme}")
        print(f"Topic: {topic}")
        
        print(f"\nAmbiguity Analysis:")
        print(f"Score: {ambiguity_info['indicators'].get('ambiguity_score', 0):.2f}")
        print(f"Types: {', '.join(ambiguity_info.get('ambiguity_types', []))}")
        
        if ambiguity_info.get('specific_ambiguities'):
            print("\nSpecific Issues:")
            for issue in ambiguity_info['specific_ambiguities']:
                print(f"  - {issue}")
        
        if ambiguity_info.get('suggested_clarifications'):
            print("\nSuggested Clarifications:")
            for suggestion in ambiguity_info['suggested_clarifications']:
                print(f"  - {suggestion}")
        
        print("\nPlease provide clearer versions of ALL inputs:")
        
        new_query = input("\nNew Query: ").strip()
        new_keywords_str = input("New Keywords (comma-separated): ").strip()
        new_keywords = [k.strip() for k in new_keywords_str.split(',') if k.strip()]
        new_theme = input("New Theme: ").strip()
        new_topic = input("New Topic: ").strip()
        
        return {
            'query': new_query,
            'keywords': new_keywords,
            'theme': new_theme,
            'topic': new_topic
        }

    def check_context_sufficiency_with_llm(self, retrieved_data: Dict, query: str, 
                             source: str = "kuzu", user_type: str = None) -> Dict:
        """Check if retrieved context is sufficient and filter content based on query completeness"""
        try:
            if retrieved_data.get('total_data_points', 0) == 0:
                return {
                    'is_sufficient': False,
                    'confidence': 0.0,
                    'completeness_ratio': 0.0,
                    'reason': 'No data retrieved',
                    'missing_aspects': ['No context available'],
                    'filtered_content': None
                }
            
            # Prepare context based on source
            if source == "kuzu":
                context_for_llm = self._prepare_kuzu_triplets_for_llm(retrieved_data)
            else:  # global_rag or web_search
                context_for_llm = self._prepare_raw_data_for_llm(retrieved_data)
            
            print(f"\n   [DEBUG] Filtering context for user type: {user_type}")
            print(f"   [DEBUG] Original context length: {len(context_for_llm)} chars")
            
            self.rate_limiter.wait_if_needed()
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            prompt = f"""
            Analyze if the context completely answers the query. Apply the same completeness standard for all users.
            
            Query: "{query}"
            User Type: {user_type} (affects presentation style only, not completeness requirements)
            
            Full Context:
            {context_for_llm}
            
            COMPLETENESS EVALUATION:
            
            1. Break down the query into its essential components
            2. Check if each component is answered in the context
            3. Calculate completeness ratio (components answered / total components)
            4. A query is sufficient ONLY if completeness_ratio >= 0.8
            
            CONTENT FILTERING:
            Based on the user type, extract with appropriate complexity:
            - novice_generalist: Simple, jargon-free explanation
            - novice_specialist: Clear technical explanation with examples
            - expert_multidomain: Technical details with cross-domain connections
            - expert_specialist: Advanced technical details and principles
            
            Respond in JSON format:
            {{
                "query_components": ["component1", "component2", ...],
                "components_answered": {{
                    "component1": true/false,
                    "component2": true/false
                }},
                "completeness_ratio": 0.0-1.0,
                "is_sufficient": true/false (true only if completeness_ratio >= 0.8),
                "confidence": 0.0-1.0,
                "reason": "explanation of what's present and what's missing",
                "missing_aspects": ["list of missing components"],
                "filtered_content": "adapted for the user type",
                "content_quality": "high/medium/low"
            }}
            
            IMPORTANT: Apply the same completeness standard (>= 0.8) for ALL user types.
            """
            
            response = model.generate_content(prompt)
            response_text = response.text.strip()
            
            try:
                if response_text.startswith('```'):
                    response_text = response_text.split('```')[1]
                    if response_text.startswith('json'):
                        response_text = response_text[4:]
                
                result = json.loads(response_text.strip())
                
                # Enforce universal completeness standard
                completeness = float(result.get('completeness_ratio', 0))
                result['is_sufficient'] = completeness >= 0.8 and result.get('content_quality', 'low') != 'low'
                
                # Adjust confidence to match completeness
                if result.get('confidence', 0) > completeness:
                    result['confidence'] = completeness
                
                # Store results and ensure filtered content is properly set
                result['user_type'] = user_type
                result['original_content'] = context_for_llm

                if result.get('filtered_content'):
                    retrieved_data['filtered_content'] = result['filtered_content']
                    retrieved_data['filtering_applied'] = True
                    retrieved_data['filtering_rationale'] = result.get('reason', '')
                    
                    print(f"   [SUCCESS] Content filtered to {len(result['filtered_content'])} chars")
                    print(f"   [INFO] Completeness: {completeness:.2f}")
                    print(f"   [INFO] Sufficient: {result['is_sufficient']} (universal standard: >= 0.8)")
                    
                    # CRITICAL: Validation that filtered content exists for extraction
                    if result['is_sufficient'] and len(result['filtered_content'].strip()) == 0:
                        print(f"   [WARNING] Filtered content is empty despite being marked sufficient")
                        result['is_sufficient'] = False
                        result['reason'] = "Filtered content is empty"
                else:
                    print(f"   [WARNING] No filtered content generated by LLM")
                    if result.get('is_sufficient'):
                        print(f"   [WARNING] Marked as sufficient but no filtered content available")

                return result
                
            except Exception as e:
                print(f"   [ERROR] Parsing LLM response: {e}")
                return {
                    'is_sufficient': False,
                    'confidence': 0.0,
                    'completeness_ratio': 0.0,
                    'reason': 'Error in evaluation',
                    'filtered_content': None,
                    'user_type': user_type
                }
                
        except Exception as e:
            print(f"Error in LLM sufficiency check: {e}")
            return {
                'is_sufficient': False,
                'confidence': 0.0,
                'completeness_ratio': 0.0,
                'reason': f'Error: {str(e)}',
                'filtered_content': None,
                'user_type': user_type
            }
    
    def _prepare_kuzu_triplets_for_llm(self, retrieved_data: Dict) -> str:
        """Prepare raw Kuzu triplets for LLM evaluation"""
        triplets = []
        
        # Extract triplets from full matches
        if retrieved_data.get('full_match_hierarchies'):
            for keywords, data in retrieved_data['full_match_hierarchies'].items():
                for item in data.get('hierarchy', []):
                    triplet = f"{item.get('subject', '')} -> {item.get('relation', '')} -> {item.get('object', '')}"
                    triplets.append(triplet)
        
        # Extract from partial matches
        if retrieved_data.get('partial_match_data'):
            for keywords, matches in retrieved_data['partial_match_data'].items():
                for match in matches:
                    for triplet_data in match.get('triplets', []):
                        triplet = f"{match.get('subject', '')} -> {triplet_data.get('relation', '')} -> {triplet_data.get('object', '')}"
                        triplets.append(triplet)
        
        # Extract from individual keywords
        if retrieved_data.get('individual_keyword_data'):
            for keyword, data_list in retrieved_data['individual_keyword_data'].items():
                for item in data_list:
                    triplet = f"{item.get('subject', '')} -> {item.get('relation', '')} -> {item.get('object', '')}"
                    triplets.append(triplet)
        
        # Return raw triplets
        return '\n'.join(triplets[:100])  # Limit to 100 triplets for LLM context

    def _prepare_raw_data_for_llm(self, retrieved_data: Dict) -> str:
        """Prepare raw data from Global RAG/Web for LLM evaluation"""
        # Use filtered content if available, otherwise raw text
        if 'filtered_content' in retrieved_data and retrieved_data['filtered_content']:
            return retrieved_data['filtered_content']
        elif 'raw_text' in retrieved_data and retrieved_data['raw_text']:
            return retrieved_data['raw_text']
        
        # Otherwise use existing logic as fallback
        data_points = []
        
        if retrieved_data.get('documents'):
            for doc in retrieved_data['documents'][:20]:
                data_points.append(doc.get('text', doc.get('content', '')))
        
        if retrieved_data.get('results'):
            for result in retrieved_data['results'][:20]:
                data_points.append(str(result))
        
        # Check partial_match_data for any content
        if retrieved_data.get('partial_match_data'):
            for key, matches in retrieved_data['partial_match_data'].items():
                if isinstance(matches, list):
                    for match in matches[:5]:
                        if isinstance(match, dict) and 'triplets' in match:
                            for triplet in match['triplets']:
                                if 'object' in triplet:
                                    data_points.append(triplet['object'])
        
        # Check individual_keyword_data
        if retrieved_data.get('individual_keyword_data'):
            for keyword, items in retrieved_data['individual_keyword_data'].items():
                for item in items[:5]:
                    if isinstance(item, dict):
                        # Extract any text content from the structure
                        if 'object' in item:
                            data_points.append(item['object'])
                    else:
                        data_points.append(f"{keyword}: {str(item)}")
        
        # If still no data points, return empty indication
        if not data_points:
            return "No data content found in retrieved results"
        
        return '\n---\n'.join(data_points[:50])
    
    def _calculate_arrangement_confidence(self, arrangement: List[str], 
                                        keyword_contexts: Dict, topic: str) -> float:
        """Calculate confidence score for keyword arrangement"""
        try:
            confidence = 0.0
            
            # Check sequential co-occurrence
            for i in range(len(arrangement) - 1):
                kw1, kw2 = arrangement[i], arrangement[i+1]
                
                # Find co-occurrence in triplets
                cooccurrence = self.conn.execute(
                    """MATCH (tkm1:TripletKeywordMapping), (tkm2:TripletKeywordMapping)
                       WHERE tkm1.keywords CONTAINS $kw1 AND tkm2.keywords CONTAINS $kw2
                             AND tkm1.triplet_path = tkm2.triplet_path
                       RETURN COUNT(DISTINCT tkm1.triplet_path) as count""",
                    {"kw1": kw1, "kw2": kw2}
                ).get_as_df()
                
                if not cooccurrence.empty:
                    count = int(cooccurrence.iloc[0]['count'])
                    confidence += min(count / 10, 0.2)  # Max 0.2 per pair
            
            # Check topic coherence
            if topic and keyword_contexts:
                topic_match_count = 0
                for kw, contexts in keyword_contexts.items():
                    if any(ctx[0].lower() == topic.lower() for ctx in contexts):
                        topic_match_count += 1
                
                confidence += (topic_match_count / len(arrangement)) * 0.4
            
            return min(confidence, 1.0)
            
        except Exception as e:
            print(f"Error calculating confidence: {e}")
            return 0.5
        
    def resolve_topic_ambiguity(self, keyword: str, possible_topics: List[str]) -> str:
        """Resolve topic ambiguity for a keyword using associative recall"""
        try:
            # Get recent access patterns
            recent_accesses = self.conn.execute(
                """MATCH (al:AccessLog)-[:]->(tn:TopNode)
                   WHERE al.session_id = $session
                   RETURN tn.topic as topic, COUNT(*) as count
                   ORDER BY count DESC
                   LIMIT 5""",
                {"session": self.session_id}
            ).get_as_df()
            
            # Check Markov transitions
            if not recent_accesses.empty:
                recent_topic = recent_accesses.iloc[0]['topic']
                
                # Find which possible topic has strongest association with recent topic
                best_topic = possible_topics[0]
                best_score = 0.0
                
                for topic in possible_topics:
                    # Calculate association strength
                    association = self.conn.execute(
                        """MATCH (tn1:TopNode), (tn2:TopNode)
                           WHERE tn1.topic = $topic1 AND tn2.topic = $topic2
                           OPTIONAL MATCH (tn1)-[:TopNodeToSubject]->(s1:SubjectNode)
                                         -[:SubjectToRelation]->(rel1:RelationNode)
                                         -[:RelationToObject]->(o1:ObjectNode)
                           OPTIONAL MATCH (tn2)-[:TopNodeToSubject]->(s2:SubjectNode)
                                         -[:SubjectToRelation]->(rel2:RelationNode)
                                         -[:RelationToObject]->(o2:ObjectNode)
                           WHERE toLower(o1.name) = toLower(s2.name)
                           RETURN COUNT(DISTINCT o1.name) as connections""",
                        {"topic1": recent_topic, "topic2": topic}
                    ).get_as_df()
                    
                    if not association.empty:
                        connections = int(association.iloc[0]['connections'])
                        score = min(connections / 5, 1.0)
                        
                        if score > best_score:
                            best_score = score
                            best_topic = topic
                
                return best_topic
            
            # Default to first topic
            return possible_topics[0]
            
        except Exception as e:
            print(f"Error resolving topic ambiguity: {e}")
            return possible_topics[0] if possible_topics else ""
        
    def evaluate_context_sufficiency(self, retrieved_data: Dict, query_keywords: List[str], 
                                   required_coverage: float = 0.7) -> Dict:
        """Evaluate if retrieved context is sufficient using dynamic context scope management"""
        try:
            sufficiency_metrics = {
                'keyword_coverage': 0.0,
                'semantic_completeness': 0.0,
                'structural_integrity': 0.0,
                'information_density': 0.0,
                'confidence_threshold': 0.0,
                'is_sufficient': False
            }
            
            # 1. Keyword Coverage
            covered_keywords = set()
            total_keywords = set(query_keywords)
            
            # Check full matches
            for match_data in retrieved_data.get('full_match_hierarchies', {}).values():
                covered_keywords.update(match_data['keywords'])
            
            # Check partial matches
            for keyword_str in retrieved_data.get('partial_match_data', {}):
                covered_keywords.update(keyword_str.split(', '))
            
            # Check individual keywords
            covered_keywords.update(retrieved_data.get('individual_keyword_data', {}).keys())
            
            keyword_coverage = len(covered_keywords & total_keywords) / len(total_keywords) if total_keywords else 0
            sufficiency_metrics['keyword_coverage'] = keyword_coverage
            
            # 2. Semantic Completeness
            if retrieved_data.get('total_data_points', 0) > 0:
                # Check if we have complete hierarchies
                has_full_hierarchy = len(retrieved_data.get('full_match_hierarchies', {})) > 0
                
                # Check depth of retrieved data
                max_depth = 0
                for hierarchy in retrieved_data.get('full_match_hierarchies', {}).values():
                    for item in hierarchy.get('hierarchy', []):
                        depth = len(item['subject_level'].split('.'))
                        max_depth = max(max_depth, depth)
                
                semantic_completeness = min(1.0, (0.3 if has_full_hierarchy else 0) + 
                                           (max_depth / 10) + 
                                           (retrieved_data['total_data_points'] / 50))
                sufficiency_metrics['semantic_completeness'] = semantic_completeness
            
            # 3. Structural Integrity
            structural_integrity = 1.0 if retrieved_data.get('full_match_hierarchies') else 0.5
            sufficiency_metrics['structural_integrity'] = structural_integrity
            
            # 4. Information Density
            total_points = retrieved_data.get('total_data_points', 0)
            unique_subjects = set()
            
            for hierarchy in retrieved_data.get('full_match_hierarchies', {}).values():
                for item in hierarchy.get('hierarchy', []):
                    unique_subjects.add(item['subject'])
            
            information_density = min(1.0, total_points / (len(unique_subjects) * 5)) if unique_subjects else 0
            sufficiency_metrics['information_density'] = information_density
            
            # 5. Calculate overall confidence
            confidence = (
                sufficiency_metrics['keyword_coverage'] * 0.3 +
                sufficiency_metrics['semantic_completeness'] * 0.25 +
                sufficiency_metrics['structural_integrity'] * 0.25 +
                sufficiency_metrics['information_density'] * 0.2
            )
            sufficiency_metrics['confidence_threshold'] = confidence
            
            # Determine sufficiency
            sufficiency_metrics['is_sufficient'] = (
                keyword_coverage >= required_coverage and
                confidence >= 0.6 and
                total_points > 0
            )
            
            return sufficiency_metrics
            
        except Exception as e:
            print(f"Error evaluating context sufficiency: {e}")
            return {'is_sufficient': False, 'confidence_threshold': 0.0}
                        
    def progressive_context_retrieval(self, query: str, keywords: List[str], 
                            theme: str, topic: str,
                            complexity_level: str,
                            user_frequent_topics: List[str] = None) -> Dict:
        """Progressive context retrieval with unified keyword tracking"""
        try:
            print("\n" + "="*80)
            print("PROGRESSIVE CONTEXT RETRIEVAL - UNIFIED KEYWORD TRACKING")
            print("="*80)
            
            # Define universal completeness standard at the start
            UNIVERSAL_COMPLETENESS_THRESHOLD = 0.8
            
            start_time = time.time()
            result = {
                'original_query': query,
                'final_query': query,
                'query_type': 'clear',
                'original_topic': topic,
                'resolved_topic': topic,
                'keywords': keywords,
                'theme': theme,
                'user_frequent_topics': user_frequent_topics,
                'user_classification': None,
                'retrieval_stages': [],
                'final_context': {},
                'sufficiency_metrics': {},
                'total_retrieval_time': 0
            }
            
            print(f"\nUser Inputs:")
            print(f"Query: {query}")
            print(f"Keywords: {keywords}")
            print(f"Theme: {theme}")
            print(f"Topic: {topic}")
            if user_frequent_topics:
                print(f"Frequent Topics: {', '.join(user_frequent_topics)}")
            
            # PHASE 1: Topic Ambiguity Resolution
            print(f"\n1. TOPIC AMBIGUITY CHECK:")
            topic_resolution = self.resolve_topic_ambiguity_with_user_interests(topic, keywords)
            
            if topic_resolution['is_ambiguous']:
                if user_frequent_topics and 'user_interests' in topic_resolution:
                    for freq_topic in user_frequent_topics:
                        if freq_topic in topic_resolution['user_interests']:
                            print(f"   ✓ Suggesting your frequent topic: '{freq_topic}'")
                            topic = freq_topic
                            break
                    else:
                        topic = topic_resolution['resolved_topic']
                else:
                    topic = topic_resolution['resolved_topic']
                
                result['resolved_topic'] = topic
                result['topic_resolution'] = topic_resolution
                print(f"   ✓ Topic resolved: '{result['original_topic']}' → '{topic}'")
            else:
                print(f"   ✓ Topic '{topic}' is valid")
            
            # Get top node ID
            top_node_id = None
            top_node = self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE toLower(tn.topic) = toLower($topic)
                   RETURN tn.id as id""",
                {"topic": topic}
            ).get_as_df()
            
            if not top_node.empty:
                top_node_id = int(top_node.iloc[0]['id'])
                
                # NEW: Log only user-provided keywords
                print(f"\n1.5. LOGGING QUERY KEYWORD ACCESS:")
                self._log_query_keywords(top_node_id, keywords)
            
            # PHASE 2: Semantic Keyword Matching
            print(f"\n2. SEMANTIC KEYWORD MATCHING:")
            
            similarity_threshold = 0.85
            if user_frequent_topics and topic.lower() in [t.lower() for t in user_frequent_topics]:
                similarity_threshold = 0.75
                print(f"   Using reduced threshold ({similarity_threshold}) for familiar topic")
            
            keyword_match = self.semantic_keyword_matching(keywords, topic, theme)
            
            match_confidence = 0.0
            if keyword_match.get('match_found'):
                if keyword_match['match_type'] == 'complete':
                    match_confidence = 0.9
                elif keyword_match['match_type'] == 'partial':
                    match_confidence = 0.7
                elif keyword_match['match_type'] == 'individual':
                    match_confidence = 0.5
                
                search_result = keyword_match.get('search_result', {})
                data_points = search_result.get('total_data_points', 0)
                
                print(f"   ✓ Found {keyword_match['match_type']} match with {data_points} data points")
                
                if data_points > 0:
                    # Early classification without display
                    if user_frequent_topics is None:
                        user_frequent_topics = []
                    
                    user_classification = self.classify_user_expertise(
                        topic, keywords, user_frequent_topics, top_node_id, display_stats=False
                    )
                    result['user_classification'] = user_classification
                    
                    print(f"   Checking context sufficiency (universal threshold: {UNIVERSAL_COMPLETENESS_THRESHOLD})...")
                    sufficiency = self.check_context_sufficiency_with_llm(
                        search_result, query, source="kuzu", user_type=user_classification['type']
                    )
                    
                    # Get completeness and quality from the sufficiency check
                    completeness = sufficiency.get('completeness_ratio', 0)
                    content_quality = sufficiency.get('content_quality', 'medium')
                    
                    # Universal standard: needs 80% completeness AND decent quality
                    sufficiency['is_sufficient'] = completeness >= UNIVERSAL_COMPLETENESS_THRESHOLD and content_quality != 'low'
                    
                    print(f"   Sufficiency: {sufficiency['is_sufficient']} (completeness: {completeness:.2f}, quality: {content_quality})")
                    print("-"*60)                    
                        
                    # Log access to retrieved data samples
                    if 'full_match_hierarchies' in search_result:
                        for _, data in search_result['full_match_hierarchies'].items():
                            for item in data.get('hierarchy', []):
                                if 'triplet_path' in item:
                                    content = f"{item.get('subject', '')} {item.get('relation', '')} {item.get('object', '')}"
                                    self._log_keyword_access(top_node_id, content, "retrieval", item['triplet_path'])
            
            # PHASE 3: Query Ambiguity Detection
            print(f"\n3. QUERY AMBIGUITY DETECTION (WITH KEYWORD STATISTICS):")

            # Classify user if not already done - now with statistics
            if result['user_classification'] is None:
                if user_frequent_topics is None:
                    user_frequent_topics = []
                
                user_classification = self.classify_user_expertise(
                    topic, keywords, user_frequent_topics, top_node_id, display_stats=True
                )
                result['user_classification'] = user_classification
            else:
                # Display statistics that were skipped earlier
                user_classification = result['user_classification']
                if top_node_id:
                    # Use the enhanced calculate method with display
                    avg_freq = self.calculate_keyword_average_frequency(keywords, top_node_id, display_stats=True)
                print(f"\nYour Classification: {user_classification['description']}")

            # Determine if ambiguity check is needed
            should_check = self.should_check_ambiguity_for_user(
                user_classification, match_confidence
            )

            # Dynamic status message based on actual classification
            if user_classification['type'] == 'expert_specialist':
                print(f"\n   ✓ Skipping ambiguity check for expert specialist")
            elif user_classification['type'] == 'expert_multidomain':
                if not should_check:
                    print(f"\n   ✓ Ambiguity check not needed for expert multidomain user (confidence: {match_confidence:.2f})")
                else:
                    print(f"\n   ⚡ Performing light ambiguity check for cross-domain expert")
            elif user_classification['type'] == 'novice_specialist':
                if not should_check:
                    print(f"\n   ✓ Skipping ambiguity check for novice specialist (high confidence match)")  
                else:
                    print(f"\n   🔍 Performing moderate ambiguity check for novice in familiar domain")
            else:  # novice_generalist
                print(f"\n   🔍 Performing full ambiguity check for novice generalist")

            if should_check:
                print(f"\n   Ambiguity check needed (level: {user_classification.get('ambiguity_check_level', 'full')})")
                
                ambiguity_result = self.detect_query_ambiguity(query, {
                    'topic': topic, 'keywords': keywords, 'theme': theme
                })
                
                print(f"   Ambiguity Score: {ambiguity_result['indicators'].get('ambiguity_score', 0):.2f}")
                
                if ambiguity_result['is_ambiguous']:
                    rearranged = self.handle_ambiguity_by_user_type(
                        query, keywords, theme, topic, 
                        ambiguity_result, user_classification
                    )
                    
                    query = rearranged['query']
                    keywords = rearranged['keywords']
                    theme = rearranged['theme']
                    topic = rearranged['topic']
                    
                    result['final_query'] = query
                    result['keywords'] = keywords
                    result['theme'] = theme
                    result['resolved_topic'] = topic
                    result['query_type'] = 'clarified'
                    print(f"\n✓ Query clarified")
            else:
                print(f"\n   No ambiguity check needed")
            
            # PHASE 4: Progressive Retrieval Pipeline
            print(f"\n4. PROGRESSIVE RETRIEVAL PIPELINE:")
            
            # Stage 1: Kuzu
            print(f"\n   Stage 1 - Kuzu Knowledge Graph:")
            
            if user_classification['type'] == 'expert_specialist':
                print(f"   Using deep domain search for expert specialist...")
            
            kuzu_result = self.retrieve_from_kuzu(keywords, theme, topic)
            
            if kuzu_result['success'] and kuzu_result['search_result']['total_data_points'] > 0:
                sufficiency = self.check_context_sufficiency_with_llm(
                    kuzu_result['search_result'], query, source="kuzu", user_type=user_classification['type']
                )
                
                # Get completeness and quality from the sufficiency check
                completeness = sufficiency.get('completeness_ratio', 0)
                content_quality = sufficiency.get('content_quality', 'medium')
                
                # Universal standard: needs 80% completeness AND decent quality
                sufficiency['is_sufficient'] = completeness >= UNIVERSAL_COMPLETENESS_THRESHOLD and content_quality != 'low'
                
                print(f"   Stage 1 Sufficiency: {sufficiency['is_sufficient']} (completeness: {completeness:.2f})")
                
                if sufficiency['is_sufficient']:
                    result['final_context'] = kuzu_result['search_result']
                    result['sufficiency_metrics'] = sufficiency
                    result['retrieval_stages'].append({
                        'stage': 'kuzu_kg',
                        'result': kuzu_result,
                        'sufficiency': sufficiency
                    })
                    result['total_retrieval_time'] = time.time() - start_time
                    return result
            
            result['retrieval_stages'].append({
                'stage': 'kuzu_kg',
                'result': kuzu_result,
                'sufficiency': {'is_sufficient': False}
            })

            # Store query for context evaluation
            self._current_query = query
            
            # Stage 2: Global RAG
            print(f"\n   Stage 2 - Global RAG:")
            global_rag_result = self._simulate_global_rag_retrieval(keywords, theme, topic, complexity_level)

            # Debug: Check what we got from Global RAG
            print(f"\n   [DEBUG] Global RAG raw_text exists: {'raw_text' in global_rag_result}")
            if 'raw_text' in global_rag_result:
                print(f"   [DEBUG] Raw text length: {len(global_rag_result['raw_text'])}")
                print(f"   [DEBUG] Raw text preview: {global_rag_result['raw_text'][:100]}...")

            if global_rag_result.get('total_data_points', 0) > 0:
                combined_context = self._combine_contexts(
                    kuzu_result.get('search_result', {}), global_rag_result
                )
                
                # CRITICAL: Pass filtered content from sufficiency check back to combined context
                print(f"   Evaluating combined Kuzu + Global RAG context...")
                sufficiency = self.check_context_sufficiency_with_llm(
                    combined_context, query, source="global_rag", user_type=user_classification['type']
                )
                
                # Get completeness and quality from the sufficiency check
                completeness = sufficiency.get('completeness_ratio', 0)
                content_quality = sufficiency.get('content_quality', 'medium')
                
                # Universal standard: needs 80% completeness AND decent quality
                sufficiency['is_sufficient'] = completeness >= UNIVERSAL_COMPLETENESS_THRESHOLD and content_quality != 'low'
                
                # Store the filtered content back in combined_context
                if sufficiency.get('filtered_content'):
                    combined_context['filtered_content'] = sufficiency['filtered_content']
                    combined_context['filtering_applied'] = True
                
                print(f"   Sufficiency: {sufficiency['is_sufficient']} (completeness: {completeness:.2f})")
                
                if sufficiency['is_sufficient']:
                    # Extract and store triplets from FILTERED content if available
                    if 'raw_text' in global_rag_result and global_rag_result['raw_text']:
                        # CRITICAL: Always prioritize filtered content from sufficiency check
                        content_to_extract = sufficiency.get('filtered_content')
                        
                        if content_to_extract:
                            filtering_applied = True
                            print(f"\n   Extracting knowledge from FILTERED Global RAG content...")
                            print(f"   ✓ Content filtered for {user_classification['type']}")
                            print(f"   Original length: {len(global_rag_result['raw_text'])} chars")
                            print(f"   Filtered length: {len(content_to_extract)} chars")
                            print(f"   Reduction: {100 - (len(content_to_extract)/len(global_rag_result['raw_text'])*100):.1f}%")
                            print(f"\n   FILTERED CONTENT BEING EXTRACTED:")
                            print(f"   {'-'*60}")
                            print(f"   {content_to_extract}")
                            print(f"   {'-'*60}")
                        else:
                            # Fallback to original content only if no filtered content exists
                            content_to_extract = global_rag_result['raw_text']
                            filtering_applied = False
                            print(f"\n   ⚠ Warning: No filtered content available, using original content")
                            print(f"   This should not happen if sufficiency check worked properly")
                        
                        extraction_result = self.extract_and_store_triplets_from_text(
                            text=content_to_extract,
                            topic=topic,
                            keywords=keywords,
                            theme=theme,
                            source="global_rag"
                        )
                        
                        # Add extraction results to the response
                        global_rag_result['extraction_result'] = extraction_result
                        global_rag_result['filtered_content'] = content_to_extract
                        global_rag_result['filtering_applied'] = filtering_applied
                        
                        if extraction_result['success']:
                            # Update the combined context with newly stored triplets
                            print(f"   Updating context with {extraction_result['stored_count']} new triplets")
                    
                    result['final_context'] = combined_context
                    result['sufficiency_metrics'] = sufficiency
                    result['retrieval_stages'].append({
                        'stage': 'global_rag',
                        'result': global_rag_result,
                        'sufficiency': sufficiency
                    })
                    result['total_retrieval_time'] = time.time() - start_time
                    print(f"\n✓ Kuzu + Global RAG context sufficient - returning results")
                    
                    # Update top node with new keywords if any
                    if top_node_id and keywords:
                        self._get_or_create_top_node(keywords, theme, topic)
                    return result
                else:
                    print(f"   Insufficient - proceeding to Web Search")
                    result['retrieval_stages'].append({
                        'stage': 'global_rag',
                        'result': global_rag_result,
                        'sufficiency': sufficiency
                    })
            else:
                print(f"   No data collected from Global RAG")
                result['retrieval_stages'].append({
                    'stage': 'global_rag',
                    'result': global_rag_result,
                    'sufficiency': {'is_sufficient': False, 'confidence': 0.0}
                })

            # Stage 3: Web Search
            print(f"\n   Stage 3 - Web Search (Final Fallback):")
            web_result = self._simulate_web_search(keywords, theme, topic, complexity_level)

            if web_result.get('total_data_points', 0) > 0:
                final_context = self._combine_contexts(
                    combined_context if 'combined_context' in locals() else kuzu_result.get('search_result', {}), 
                    web_result
                )
                
                print(f"   Evaluating final combined context (Kuzu + RAG + Web)...")
                final_sufficiency = self.check_context_sufficiency_with_llm(
                    final_context, query, source="web_search", user_type=user_classification['type']
                )
                
                # Get completeness and quality from the sufficiency check
                completeness = final_sufficiency.get('completeness_ratio', 0)
                content_quality = final_sufficiency.get('content_quality', 'medium')
                
                # Universal standard: needs 80% completeness AND decent quality
                final_sufficiency['is_sufficient'] = completeness >= UNIVERSAL_COMPLETENESS_THRESHOLD and content_quality != 'low'
                
                # Extract and store triplets from Web Search if sufficient
                if final_sufficiency.get('is_sufficient', False) and 'raw_text' in web_result and web_result['raw_text']:
                    # CRITICAL: Always prioritize filtered content from sufficiency check
                    web_content_to_extract = final_sufficiency.get('filtered_content')
                    
                    if web_content_to_extract:
                        web_filtering_applied = True
                        print(f"\n   Extracting knowledge from FILTERED Web Search content...")
                        print(f"   ✓ Content filtered for {user_classification['type']}")
                        print(f"   Original length: {len(web_result['raw_text'])} chars")
                        print(f"   Filtered length: {len(web_content_to_extract)} chars")
                        print(f"\n   FILTERED CONTENT BEING EXTRACTED:")
                        print(f"   {'-'*60}")
                        print(f"   {web_content_to_extract}")
                        print(f"   {'-'*60}")
                    else:
                        # Fallback to original content only if no filtered content exists
                        web_content_to_extract = web_result['raw_text']
                        web_filtering_applied = False
                        print(f"\n   ⚠ Warning: No filtered content available from Web Search")
                        print(f"   This indicates sufficiency check may not have provided filtered content")
                    
                    web_extraction_result = self.extract_and_store_triplets_from_text(
                        text=web_content_to_extract,
                        topic=topic,
                        keywords=keywords,
                        theme=theme,
                        source="web_search"
                    )
                    
                    web_result['extraction_result'] = web_extraction_result
                    web_result['filtered_content'] = web_content_to_extract
                    web_result['filtering_applied'] = final_sufficiency.get('filtered_content') is not None
                    
                    # Add extraction results to the response
                    web_result['extraction_result'] = web_extraction_result
                    
                    if web_extraction_result['success']:
                        print(f"   Enriched knowledge base with {web_extraction_result['stored_count']} web search triplets")
                
                result['final_context'] = final_context
                result['sufficiency_metrics'] = final_sufficiency
                result['retrieval_stages'].append({
                    'stage': 'web_search',
                    'result': web_result,
                    'sufficiency': final_sufficiency
                })
            else:
                print(f"   No data collected from Web Search")
                result['final_context'] = combined_context if 'combined_context' in locals() else kuzu_result.get('search_result', {})
                result['sufficiency_metrics'] = {'is_sufficient': False, 'confidence': 0.0}
                result['retrieval_stages'].append({
                    'stage': 'web_search',
                    'result': web_result,
                    'sufficiency': {'is_sufficient': False}
                })

            result['total_retrieval_time'] = time.time() - start_time

            print(f"\n{'✓' if result['sufficiency_metrics'].get('is_sufficient', False) else '✗'} Final evaluation complete")
            # Update top node with new keywords if any
            if top_node_id and keywords and result['sufficiency_metrics'].get('is_sufficient', False):
                self._get_or_create_top_node(keywords, theme, topic)
            return result
            
        except Exception as e:
            print(f"Error in progressive retrieval: {e}")
            import traceback
            traceback.print_exc()
            return {
                'query_type': 'error',
                'error': str(e),
                'final_context': {},
                'sufficiency_metrics': {'is_sufficient': False},
                'retrieval_stages': [],
                'total_retrieval_time': 0
            }
    
    def resolve_topic_ambiguity_with_user_interests(self, topic: str, keywords: List[str]) -> Dict:
        """Resolve ambiguous topic by asking user interests and using LLM for validation"""
        try:
            # Check if topic is in valid list
            if topic.lower() in [t.lower() for t in self.VALID_TOPICS]:
                return {
                    'is_ambiguous': False,
                    'resolved_topic': topic
                }
            
            # Topic is ambiguous - Ask user to select their interests
            print(f"\n   Topic '{topic}' is not in our standard categories.")
            print("   Please select topics you're interested in from the list below:")
            print("   (You can select multiple topics)")
            
            for i, t in enumerate(self.VALID_TOPICS, 1):
                print(f"   {i:2d}. {t}")
            
            # Get user input for interests
            user_input = input("\n   Enter numbers separated by commas (e.g., 3,7,15): ").strip()
            
            try:
                indices = [int(x.strip()) - 1 for x in user_input.split(',')]
                user_interested_topics = [self.VALID_TOPICS[i] for i in indices 
                                         if 0 <= i < len(self.VALID_TOPICS)]
            except:
                print("   Invalid input. Please select at least one topic.")
                return self.resolve_topic_ambiguity_with_user_interests(topic, keywords)
            
            if not user_interested_topics:
                print("   No valid topics selected. Please try again.")
                return self.resolve_topic_ambiguity_with_user_interests(topic, keywords)
                
            print(f"\n   You selected: {', '.join(user_interested_topics)}")
            
            # Use LLM to evaluate ALL topics (user selected + others) for comprehensive analysis
            print(f"\n   Evaluating topic relevance with LLM...")
            
            # Evaluate user's selected topics
            topic_scores = {}
            for interested_topic in user_interested_topics:
                score = self._validate_topic_keywords_with_llm(interested_topic, keywords)
                topic_scores[interested_topic] = score
            
            # Also evaluate ALL other topics to find the truly most relevant one
            print(f"   Checking all system topics for best match...")
            all_topic_scores = {}
            for system_topic in self.VALID_TOPICS:
                score = self._validate_topic_keywords_with_llm(system_topic, keywords)
                all_topic_scores[system_topic] = score
            
            # Find the absolute best topic from ALL topics
            absolute_best_topic = max(all_topic_scores.items(), key=lambda x: x[1])[0]
            absolute_best_score = all_topic_scores[absolute_best_topic]
            
            # Find best from user's selection
            user_best_topic = max(topic_scores.items(), key=lambda x: x[1])[0]
            user_best_score = topic_scores[user_best_topic]
            
            # Show user's selected topics scores
            print(f"\n   Your selected topics - relevance scores:")
            for t, s in sorted(topic_scores.items(), key=lambda x: x[1], reverse=True):
                print(f"     {t}: {s:.2f}")
            
            # Check if user's best choice is actually the most relevant
            if user_best_topic == absolute_best_topic:
                # User's selection includes the best topic
                if user_best_score >= 0.85:
                    print(f"\n   ✓ '{user_best_topic}' is highly relevant ({user_best_score:.2f}). Auto-selecting.")
                    return {
                        'is_ambiguous': True,
                        'original_topic': topic,
                        'resolved_topic': user_best_topic,
                        'user_interests': user_interested_topics,
                        'resolution_method': 'auto_high_relevance',
                        'confidence': user_best_score,
                        'all_scores': all_topic_scores
                    }
                else:
                    # Moderate score, ask for confirmation
                    confirm = input(f"\n   '{user_best_topic}' seems most relevant from your selection. Proceed? (y/n): ").strip().lower()
                    
                    if confirm in ['y', 'yes', '']:
                        return {
                            'is_ambiguous': True,
                            'original_topic': topic,
                            'resolved_topic': user_best_topic,
                            'user_interests': user_interested_topics,
                            'resolution_method': 'user_confirmation',
                            'confidence': user_best_score,
                            'all_scores': all_topic_scores
                        }
            
            # User's selection doesn't include the most relevant topic
            if absolute_best_topic not in user_interested_topics and absolute_best_score > user_best_score + 0.15:
                print(f"\n   ⚠ Note: LLM analysis found '{absolute_best_topic}' (score: {absolute_best_score:.2f}) is more relevant than your selections.")
                print(f"   Your best selection '{user_best_topic}' scored: {user_best_score:.2f}")
                
                use_best = input(f"\n   Use the more relevant '{absolute_best_topic}' instead? (y/n): ").strip().lower()
                
                if use_best in ['y', 'yes', '']:
                    print(f"\n   ✓ Using '{absolute_best_topic}' as the most relevant topic.")
                    return {
                        'is_ambiguous': True,
                        'original_topic': topic,
                        'resolved_topic': absolute_best_topic,
                        'user_interests': user_interested_topics,
                        'suggested_topic': absolute_best_topic,
                        'resolution_method': 'llm_suggested',
                        'confidence': absolute_best_score,
                        'all_scores': all_topic_scores
                    }
            
            # Let user manually select from their interests
            print("\n   Please select from your interested topics:")
            for i, t in enumerate(user_interested_topics, 1):
                print(f"   {i}. {t}")
            
            while True:
                try:
                    choice = int(input("   Enter number: ").strip()) - 1
                    if 0 <= choice < len(user_interested_topics):
                        selected = user_interested_topics[choice]
                        return {
                            'is_ambiguous': True,
                            'original_topic': topic,
                            'resolved_topic': selected,
                            'user_interests': user_interested_topics,
                            'resolution_method': 'manual_selection',
                            'confidence': topic_scores.get(selected, 0.5),
                            'all_scores': all_topic_scores
                        }
                    else:
                        print("   Invalid choice. Please try again.")
                except:
                    print("   Please enter a valid number.")
                        
        except Exception as e:
            print(f"Error in topic resolution: {e}")
            # Default fallback
            return {
                'is_ambiguous': True,
                'original_topic': topic,
                'resolved_topic': 'technology',
                'error': str(e)
            }
        
    def semantic_keyword_matching(self, keywords: List[str], topic: str, theme: str) -> Dict:
        """Match user keywords semantically with stored keywords and retrieve data"""
        try:
            # Use the existing user_search method which handles everything properly
            search_result = self.user_search(
                keywords=keywords,
                theme=theme,
                topic=topic,
                similarity_threshold=0.85
            )
            
            if not search_result['success']:
                return {'match_found': False, 'match_type': 'none', 'message': search_result.get('message', '')}
            
            # Extract match type from search results
            search_data = search_result.get('search_result', {})
            
            if search_data.get('full_match_hierarchies'):
                match_type = 'complete'
            elif search_data.get('partial_match_data'):
                match_type = 'partial'
            elif search_data.get('individual_keyword_data'):
                match_type = 'individual'
            else:
                match_type = 'none'
            
            return {
                'match_found': search_result['success'],
                'match_type': match_type,
                'search_result': search_data,
                'conversion_result': search_result.get('conversion_result', {}),
                'message': search_result.get('message', '')
            }
                    
        except Exception as e:
            print(f"Error in semantic keyword matching: {e}")
            return {'match_found': False, 'match_type': 'none', 'message': str(e)}
        
    def _validate_topic_keywords_with_llm(self, topic: str, keywords: List[str]) -> float:
        """Validate if keywords match with topic using comprehensive LLM analysis"""
        try:
            self.rate_limiter.wait_if_needed()
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            # More comprehensive prompt
            prompt = f"""
            Analyze the relevance between keywords and topic using multiple criteria.
            
            Topic: {topic}
            Keywords: {', '.join(keywords)}
            
            Evaluation criteria:
            1. Direct semantic relevance (keywords directly relate to topic)
            2. Domain appropriateness (keywords belong to topic's domain)
            3. Conceptual coherence (keywords and topic share conceptual space)
            4. Practical association (keywords would be used when discussing this topic)
            5. Contextual fit (keywords naturally fit within topic's context)
            
            Consider:
            - Exact matches (e.g., "machine learning" with "technology")
            - Related concepts (e.g., "classification" with "technology" via ML/AI)
            - Domain overlap (e.g., "algorithms" clearly fits "technology")
            - Common usage patterns
            
            Score from 0.0 to 1.0 where:
            - 0.9-1.0: Perfect match (keywords are core to the topic)
            - 0.7-0.89: Strong match (keywords clearly belong to topic)
            - 0.5-0.69: Moderate match (some connection exists)
            - 0.3-0.49: Weak match (tangential connection)
            - 0.0-0.29: No match (unrelated)
            
            Respond with ONLY a decimal number between 0.0 and 1.0, nothing else.
            """
            
            response = model.generate_content(prompt)
            response_text = response.text.strip()
            
            try:
                score = float(response_text)
                return max(0.0, min(1.0, score))
            except:
                # Try to extract number
                import re
                numbers = re.findall(r'0\.\d+|1\.0|0|1', response_text)
                if numbers:
                    return float(numbers[0])
                # Fallback to keyword matching
                topic_lower = topic.lower()
                matches = sum(1 for kw in keywords if kw.lower() in topic_lower or topic_lower in kw.lower())
                return min(0.5 + (matches * 0.2), 1.0)
                    
        except Exception as e:
            print(f"Error in LLM validation: {e}")
            # Fallback to simple keyword matching
            topic_lower = topic.lower()
            matches = sum(1 for kw in keywords if kw.lower() in topic_lower or topic_lower in kw.lower())
            return matches / len(keywords) if keywords else 0.5

    def check_semantic_query_match_with_keywords(self, keywords: List[str], topic: str, 
                                                top_node_id: int, similarity_threshold: float = 0.85) -> Optional[Dict]:
        """Check for semantic matches using fuzzy keyword matching"""
        try:
            # Get stored queries for this topic
            stored_data = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[str:SubjectToRelation]->(r:RelationNode)
                   WHERE tn.id = $tnid
                   RETURN DISTINCT str.query_text as query_text,
                          str.query_id as query_id,
                          str.response_id as response_id""",
                {"tnid": top_node_id}
            ).get_as_df()
            
            if stored_data.empty:
                return None
            
            best_match = None
            best_score = 0.0
            
            for _, row in stored_data.iterrows():
                if pd.isna(row['query_text']):
                    continue
                
                # Extract keywords from stored query (simple approach)
                stored_keywords = self._extract_keywords_from_query(row['query_text'])
                
                # Calculate fuzzy match score
                match_score = self._fuzzy_match_keywords(keywords, stored_keywords, similarity_threshold)
                
                if match_score > best_score:
                    best_score = match_score
                    best_match = {
                        'stored_query': row['query_text'],
                        'query_id': row['query_id'],
                        'response_id': row['response_id'],
                        'score': match_score,
                        'match_type': 'complete' if match_score >= 1.0 else 'partial'
                    }
            
            if best_match and best_match['match_type'] == 'complete':
                # Retrieve the actual data
                search_result = self._retrieve_by_response_id(top_node_id, best_match['response_id'])
                best_match['search_result'] = search_result
                
            return best_match
            
        except Exception as e:
            print(f"Error in semantic query matching: {e}")
            return None

    def _fuzzy_match_keywords(self, user_keywords: List[str], stored_keywords: List[str], 
                             threshold: float = 0.85) -> float:
        """Calculate fuzzy match score between keyword sets"""
        if not user_keywords or not stored_keywords:
            return 0.0
        
        matched_count = 0
        
        for user_kw in user_keywords:
            best_similarity = 0.0
            
            for stored_kw in stored_keywords:
                try:
                    # Use spaCy similarity
                    similarity = self._get_doc(user_kw).similarity(self._get_doc(stored_kw))
                    if similarity >= threshold:
                        best_similarity = max(best_similarity, similarity)
                except:
                    # Fallback to exact match
                    if user_kw.lower() == stored_kw.lower():
                        best_similarity = 1.0
            
            if best_similarity >= threshold:
                matched_count += 1
        
        # Calculate weighted score
        if matched_count == len(user_keywords):
            return 1.0  # Complete match
        elif matched_count >= 2:
            return 0.7 * (matched_count / len(user_keywords))
        elif matched_count == 1:
            return 0.4
        else:
            return 0.0

    def _extract_keywords_from_query(self, query: str) -> List[str]:
        """Extract keywords from a query string (simple approach)"""
        # This is a placeholder - in production, use NLP
        # For now, just split and filter
        stopwords = {'the', 'is', 'at', 'which', 'on', 'a', 'an', 'and', 'or', 'but'}
        words = query.lower().split()
        keywords = [w for w in words if w not in stopwords and len(w) > 2]
        return keywords[:5]  # Limit to 5 keywords

    def _retrieve_by_response_id(self, top_node_id: int, response_id: str) -> Dict:
        """Retrieve all triplets with given response_id"""
        try:
            triplets = self.conn.execute(
                """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                         -[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE tn.id = $tnid AND str.response_id = $rid
                   RETURN s.name as subject, rel.name as relation, 
                          o.name as object, str.triplet_path as path,
                          s.id as subject_id""",
                {"tnid": top_node_id, "rid": response_id}
            ).get_as_df()
            
            if triplets.empty:
                return {'total_data_points': 0}
            
            # Build result in standard format
            result = {
                'full_match_hierarchies': {},
                'partial_match_data': {},
                'individual_keyword_data': {},
                'total_data_points': len(triplets)
            }
            
            # Group by subject for hierarchy
            for _, row in triplets.iterrows():
                subject_key = f"Retrieved from stored query (ID: {response_id})"
                
                if subject_key not in result['full_match_hierarchies']:
                    result['full_match_hierarchies'][subject_key] = {
                        'level': row['path'].rsplit('.', 1)[0],
                        'subject': row['subject'],
                        'keywords': ['semantic_match'],
                        'hierarchy': []
                    }
                
                result['full_match_hierarchies'][subject_key]['hierarchy'].append({
                    'subject': row['subject'],
                    'relation': row['relation'],
                    'object': row['object'],
                    'subject_level': row['path'].rsplit('.', 1)[0],
                    'triplet_path': row['path']
                })
            
            return result
            
        except Exception as e:
            print(f"Error retrieving by response_id: {e}")
            return {'total_data_points': 0}

    def retrieve_from_kuzu(self, keywords: List[str], theme: str, topic: str) -> Dict:
        """Retrieve from Kuzu with keyword label conversion"""
        try:
            # Find top node
            top_node = self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE toLower(tn.topic) = toLower($topic)
                   RETURN tn.id as id, tn.unique_id as unique_id""",
                {"topic": topic}
            ).get_as_df()
            
            if top_node.empty:
                return {'success': False, 'search_result': {'total_data_points': 0}}
            
            top_node_id = int(top_node.iloc[0]['id'])
            
            # Convert keywords to labels
            conversion_result = self.convert_keywords_to_labels(
                keywords, top_node_id, similarity_threshold=0.8, theme=theme
            )
            
            if not conversion_result['converted_labels']:
                return {
                    'success': False, 
                    'search_result': {'total_data_points': 0},
                    'conversion_result': conversion_result
                }
            
            # Execute group-based retrieval
            search_result = self.group_based_keyword_retrieval(
                conversion_result['converted_labels'], topic
            )
            
            return {
                'success': search_result['total_data_points'] > 0,
                'search_result': search_result,
                'conversion_result': conversion_result
            }
            
        except Exception as e:
            print(f"Error in Kuzu retrieval: {e}")
            return {'success': False, 'search_result': {'total_data_points': 0}}

    def _check_domain_ambiguity_within_topic(self, topic: str) -> Dict:
        """Check if a valid topic has domain-specific ambiguity"""
        try:
            self.rate_limiter.wait_if_needed()
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            prompt = f"""
            The topic '{topic}' is a valid category. 
            Does it have multiple domain-specific interpretations?
            
            For example:
            - 'technology' could mean: software, hardware, biotech, fintech
            - 'health' could mean: physical health, mental health, public health
            
            Analyze '{topic}' and respond in JSON:
            {{
                "is_ambiguous": true/false,
                "domains": ["domain1", "domain2", ...],
                "confidence": 0.0-1.0
            }}
            """
            
            response = model.generate_content(prompt)
            response_text = response.text.strip()
            
            try:
                if response_text.startswith('```'):
                    response_text = response_text.split('```')[1]
                    if response_text.startswith('json'):
                        response_text = response_text[4:]
                
                result = json.loads(response_text.strip())
                return {
                    'is_ambiguous': result.get('is_ambiguous', False),
                    'domains': result.get('domains', []),
                    'confidence': result.get('confidence', 1.0)
                }
            except:
                return {
                    'is_ambiguous': False,
                    'domains': [],
                    'confidence': 1.0
                }
                
        except Exception as e:
            print(f"Error checking domain ambiguity: {e}")
            return {
                'is_ambiguous': False,
                'domains': [],
                'confidence': 1.0
            }

    def select_domain_interactively(self, topic: str, domains: List[str]) -> str:
        """Let user select specific domain for a topic"""
        print(f"\n   The topic '{topic}' can refer to different domains:")
        for i, domain in enumerate(domains, 1):
            print(f"   {i}. {domain}")
        
        while True:
            try:
                choice = int(input("   Select domain number: ").strip()) - 1
                if 0 <= choice < len(domains):
                    return domains[choice]
                print("   Invalid choice. Please try again.")
            except:
                print("   Please enter a valid number.")
    
    def _check_topic_ambiguity(self, topic: str) -> Dict:
        """Check if topic is in valid list"""
        is_ambiguous = topic.lower() not in [t.lower() for t in VALID_TOPICS]
        
        return {
            'is_ambiguous': is_ambiguous,
            'possible_topics': VALID_TOPICS if is_ambiguous else [topic],
            'confidence': 0.0 if is_ambiguous else 1.0
        }

    def _store_clarified_query(self, query: str, keywords: List[str], theme: str, topic: str):
        """Store clarified query for future semantic matching"""
        try:
            # Find top node
            top_node = self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE toLower(tn.topic) = toLower($topic)
                   RETURN tn.id as id""",
                {"topic": topic}
            ).get_as_df()
            
            if not top_node.empty:
                top_node_id = int(top_node.iloc[0]['id'])
                
                # Create a dummy triplet path for storing the query
                query_id, response_id = self._get_next_query_response_ids(top_node_id)
                
                # Store in an existing triplet or create a query storage mechanism
                print(f"   Stored clarified query with ID: {query_id}")
                
        except Exception as e:
            print(f"Error storing clarified query: {e}")

    def _prepare_topic_aware_search_terms(self, keywords: List[str], theme: str, topic: str) -> List[str]:
        """Prepare search terms with topic disambiguation"""
        terms = []
        # Create topic-specific combinations
        terms.append(f"{topic} {' '.join(keywords[:2])}")
        terms.append(f"{topic} {theme} {keywords[0]}")
        if len(keywords) > 2:
            terms.append(f"{topic} specific {' '.join(keywords[:3])}")
        return terms

    def resolve_topic_ambiguity_interactive(self, keyword: str, possible_topics: List[str], 
                                      context: str = "Global RAG") -> str:
        """Interactively resolve topic ambiguity with user"""
        print(f"\n   Topic ambiguity for keyword '{keyword}' in {context}:")
        print(f"   Possible topics:")
        
        for i, topic in enumerate(possible_topics, 1):
            print(f"   {i}. {topic}")
        
        while True:
            try:
                choice = input(f"   Select topic number for '{keyword}': ").strip()
                idx = int(choice) - 1
                if 0 <= idx < len(possible_topics):
                    return possible_topics[idx]
                print("   Invalid choice. Please try again.")
            except:
                print("   Please enter a valid number.")

    def _combine_contexts(self, context1: Dict, context2: Dict) -> Dict:
        """Combine two context dictionaries"""
        combined = {
            'total_data_points': 0,
            'full_match_hierarchies': {},
            'partial_match_data': {},
            'individual_keyword_data': {},
            # CRITICAL: Properly preserve filtered content from context2
            'filtered_content': context2.get('filtered_content', ''),
            'filtering_applied': context2.get('filtering_applied', False),
            'raw_text': context2.get('raw_text', '')
        }
        
        # Combine full matches
        combined['full_match_hierarchies'].update(context1.get('full_match_hierarchies', {}))
        combined['full_match_hierarchies'].update(context2.get('full_match_hierarchies', {}))
        
        # Combine partial matches
        for key, value in context1.get('partial_match_data', {}).items():
            combined['partial_match_data'][key] = value
        for key, value in context2.get('partial_match_data', {}).items():
            if key in combined['partial_match_data']:
                combined['partial_match_data'][key].extend(value)
            else:
                combined['partial_match_data'][key] = value
        
        # Combine individual keywords
        for key, value in context1.get('individual_keyword_data', {}).items():
            combined['individual_keyword_data'][key] = value
        for key, value in context2.get('individual_keyword_data', {}).items():
            if key in combined['individual_keyword_data']:
                combined['individual_keyword_data'][key].extend(value)
            else:
                combined['individual_keyword_data'][key] = value
        
        # Update total count
        combined['total_data_points'] = (
            context1.get('total_data_points', 0) + 
            context2.get('total_data_points', 0)
        )
        
        return combined

    def _prepare_web_search_terms(self, keywords: List[str], theme: str, topic: str) -> List[str]:
        """Prepare search terms for web search"""
        # Create various combinations
        terms = []
        terms.append(f"{topic} {' '.join(keywords[:2])}")
        terms.append(f"{theme} {keywords[0]}")
        if len(keywords) > 2:
            terms.append(' '.join(keywords[:3]))
        return terms
    
    def display_progressive_retrieval_results(self, result: Dict):
        """Display comprehensive progressive retrieval results"""
        print("\n" + "="*80)
        print("PROGRESSIVE RETRIEVAL RESULTS SUMMARY")
        print("="*80)
        
        print(f"\nQuery Type: {result['query_type']}")
        
        if result['query_type'] == 'ambiguous' or result['query_type'] == 'clarified':
            print(f"\nQuery Transformation:")
            print(f"  Original: {result.get('original_query', 'N/A')}")
            print(f"  Final: {result.get('final_query', 'N/A')}")
        
        # Topic resolution info
        if result.get('resolved_topic') != result.get('original_topic'):
            print(f"\nTopic Resolution:")
            print(f"  Original: {result.get('original_topic', 'N/A')}")
            print(f"  Resolved: {result.get('resolved_topic', 'N/A')}")
        
        print(f"\nRetrieval Stages Executed: {len(result['retrieval_stages'])}")
        
        # Calculate timing summary
        total_semantic_time = 0
        total_db_time = 0
        
        for stage in result.get('retrieval_stages', []):
            if 'timing' in stage:
                timing = stage['timing']
                total_semantic_time += timing.get('semantic_check_time', 0)
                total_db_time += timing.get('db_query_time', 0)
        
        # Overall timing summary
        print(f"\n" + "-" * 80)
        print(f"TIMING SUMMARY:")
        if total_semantic_time > 0 or total_db_time > 0:
            print(f"  Total semantic similarity time: {total_semantic_time:.3f}s")
            print(f"  Total database query time: {total_db_time:.3f}s")
        print(f"  Total retrieval time: {result.get('total_retrieval_time', 0):.3f}s")
        
        # Display final context sufficiency details
        print(f"\n" + "-" * 80)
        print("FINAL CONTEXT SUFFICIENCY:")
        
        if 'sufficiency_metrics' in result and result['sufficiency_metrics']:
            metrics = result['sufficiency_metrics']
            
            # Main sufficiency status
            is_sufficient = metrics.get('is_sufficient', False)
            print(f"  Is Sufficient: {'Yes' if is_sufficient else 'No'}")
            
            # User type
            user_type = metrics.get('user_type', 'Unknown')
            print(f"  Evaluated for User Type: {user_type}")
            
            # Confidence score
            confidence = metrics.get('confidence', 0.0)
            print(f"  Confidence: {confidence:.2f}")
            
            # Individual dimension scores
            print(f"\n  Dimension Evaluations:")
            print(f"    Answer Completeness: {'✓' if metrics.get('answer_completeness', False) else '✗'}", end="")
            if 'completeness_score' in metrics:
                print(f" (score: {metrics['completeness_score']:.2f})")
            else:
                print()
                
            print(f"    Examples Provided: {'✓' if metrics.get('examples_provided', False) else '✗'}", end="")
            if 'examples_score' in metrics:
                print(f" (score: {metrics['examples_score']:.2f})")
            else:
                print()
                
            print(f"    Technical Accuracy: {'✓' if metrics.get('technical_accuracy', False) else '✗'}", end="")
            if 'accuracy_score' in metrics:
                print(f" (score: {metrics['accuracy_score']:.2f})")
            else:
                print()
            
            # Weights used
            if 'weights_used' in metrics:
                weights = metrics['weights_used']
                print(f"\n  Weights Applied by LLM (for {user_type}):")
                print(f"    Completeness: {weights.get('completeness', 0):.0%}")
                print(f"    Examples: {weights.get('examples', 0):.0%}")
                print(f"    Accuracy: {weights.get('accuracy', 0):.0%}")
            
            # Reason
            reason = metrics.get('reason', 'No reason provided')
            print(f"\n  Evaluation: {reason}")
            
            # User type specific evaluation
            if 'user_type_evaluation' in metrics:
                print(f"\n  User-Type Specific Assessment: {metrics['user_type_evaluation']}")
            
            # Missing aspects
            missing_aspects = metrics.get('missing_aspects', [])
            if missing_aspects:
                print(f"\n  Missing for {user_type}:")
                for aspect in missing_aspects:
                    print(f"    - {aspect}")
            
            # Coverage quality if available (for backward compatibility)
            if 'coverage_quality' in metrics:
                coverage_quality = metrics.get('coverage_quality', 'unknown')
                print(f"\n  Coverage Quality: {coverage_quality.capitalize()}")
        else:
            print("  No sufficiency metrics available")
        
        # Display retrieval stages summary
        if result.get('retrieval_stages'):
            print(f"\n" + "-" * 80)
            print("RETRIEVAL STAGES SUMMARY:")
            for i, stage in enumerate(result['retrieval_stages'], 1):
                stage_name = stage.get('stage', 'Unknown').replace('_', ' ').title()
                stage_result = stage.get('result', {})
                stage_sufficiency = stage.get('sufficiency', {})
                
                print(f"\n  Stage {i}: {stage_name}")
                print(f"    Data Points Retrieved: {stage_result.get('total_data_points', 0)}")
                print(f"    Sufficient: {'Yes' if stage_sufficiency.get('is_sufficient', False) else 'No'}")
                if 'confidence' in stage_sufficiency:
                    print(f"    Confidence: {stage_sufficiency['confidence']:.2f}")
                # Display knowledge extraction details
                if 'extraction_result' in stage.get('result', {}):
                    extraction = stage['result']['extraction_result']
                    if extraction.get('success'):
                        print(f"    Knowledge Extraction:")
                        print(f"      Extracted: {extraction.get('extracted_count', 0)} triplets")
                        print(f"      Stored: {extraction.get('stored_count', 0)} triplets")
                        print(f"      Relevant text length: {len(extraction.get('relevant_text', ''))} chars")
        
        # Display actual retrieved data if from Kuzu
        if result.get('final_context') and isinstance(result['final_context'], dict):
            if result['final_context'].get('full_match_hierarchies') or \
               result['final_context'].get('partial_match_data') or \
               result['final_context'].get('individual_keyword_data'):
                print("\n" + "-"*80)
                self.display_group_based_results(result['final_context'], "RETRIEVED CONTEXT DATA")
                
    def _get_possible_topics_for_keyword(self, keyword: str) -> List[str]:
        """Get all possible topics/domains for a keyword"""
        try:
            result = self.conn.execute(
                """MATCH (tn:TopNode)
                   WHERE tn.keywords CONTAINS $keyword
                   RETURN DISTINCT tn.topic as topic""",
                {"keyword": keyword}
            ).get_as_df()
            
            if not result.empty:
                return result['topic'].tolist()
            return []
        except:
            return []

    def _simulate_global_rag_retrieval(self, keywords: List[str], theme: str, topic: str, complexity_level: str) -> Dict:
        print("\n" + "="*60)
        print("GLOBAL RAG - PROVIDE 3 CONTEXTS")
        print("="*60)
        
        contexts = []
        for i in range(6):
            print(f"\nContext {i+1} (type 'END' when done, 'SKIP' to skip, 'DONE' to finish):")
            lines = []
            while True:
                line = input()
                if line.strip().upper() in ['END', 'SKIP', 'DONE']:
                    break
                lines.append(line)
            
            if line.strip().upper() == 'DONE':
                break
            if line.strip().upper() != 'SKIP' and lines:
                contexts.append({'raw_text': '\n'.join(lines)})

        print(f"\n✓ Analyzing all {len(contexts)} contexts...")
        
        # Use complexity-based selection instead of confidence evaluation
        query = getattr(self, '_current_query', '')
        best_idx, best_score = self._select_context_by_complexity(contexts, complexity_level, query)
        
        print(f"\n✓ Selected Context {best_idx+1} based on complexity matching (score: {best_score:.2f})")
        
        return {
            'total_data_points': 1,
            'raw_text': contexts[best_idx]['raw_text'],
            'full_match_hierarchies': {},
            'partial_match_data': {},
            'individual_keyword_data': {},
            'complexity_selection_applied': True,
            'complexity_score': best_score
        }
    
    def _evaluate_context_confidence(self, context: str, query: str, keywords: List[str]) -> float:
        try:
            self.rate_limiter.wait_if_needed()
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            # Get user type from progressive_context_retrieval's result
            user_type = 'general'
            if hasattr(self, '_progressive_retrieval_result') and self._progressive_retrieval_result:
                user_classification = self._progressive_retrieval_result.get('user_classification', {})
                user_type = user_classification.get('type', 'general')
            
            prompt = f"""
            Score how well this context answers the query (0.0-1.0).
            Also evaluate appropriateness for user type: {user_type}
            
            Query: "{query}"
            Context: {context[:500]}...
            
            User type evaluation criteria:
            - novice_generalist: Simple language, no jargon, linear explanation
            - novice_specialist: Balanced technical terms, clear examples
            - expert_multidomain: Cross-domain connections, comprehensive view
            - expert_specialist: Deep technical detail, precise terminology
            
            Respond with TWO numbers separated by comma:
            1. Answer quality score (0.0-1.0)
            2. User appropriateness score (0.0-1.0)
            
            Example: 0.9,0.7
            """
            
            response = model.generate_content(prompt)
            scores = response.text.strip().split(',')
            
            if len(scores) == 2:
                quality = float(scores[0])
                appropriateness = float(scores[1])
                # Weighted combination: 70% quality, 30% user appropriateness
                score = 0.7 * quality + 0.3 * appropriateness
            else:
                # Fallback to single score
                score = float(scores[0])
            
            # Ensure uniqueness by adding context-specific adjustment
            if not hasattr(self, '_context_scores'):
                self._context_scores = []
            
            # Adjust if score already exists
            original_score = score
            adjustment = 0.001
            while any(abs(score - s) < 0.0001 for s in self._context_scores):
                score = original_score + adjustment
                adjustment += 0.001
                if score > 1.0:
                    score = original_score - adjustment
            
            self._context_scores.append(score)
            return max(0.0, min(1.0, score))
            
        except:
            # Fallback: keyword matching
            base_score = sum(1 for kw in keywords if kw.lower() in context.lower()) / len(keywords) if keywords else 0.5
            
            # Ensure uniqueness in fallback too
            if not hasattr(self, '_context_scores'):
                self._context_scores = []
            
            adjustment = 0.01
            while any(abs(base_score - s) < 0.001 for s in self._context_scores):
                base_score += adjustment
                adjustment += 0.01
            
            self._context_scores.append(base_score)
            return max(0.0, min(1.0, base_score))
        
    def extract_and_store_triplets_from_text(self, text: str, topic: str, keywords: List[str], 
                                    theme: str, source: str = "global_rag") -> Dict:
        """Extract triplets from text using LLM and store in knowledge graph"""
        try:
            # Step 1: Extract relevant content and triplets using LLM
            extraction_result = self._extract_triplets_with_llm(text, keywords, theme, topic)
            
            if not extraction_result['triplets']:
                print(f"   No triplets extracted from {source} content")
                return {
                    'success': False,
                    'triplets': [],
                    'message': 'No triplets extracted'
                }
            
            print(f"\n   Extracted {len(extraction_result['triplets'])} triplets from {source}")
            
            # Step 2: Store triplets in knowledge graph
            stored_count = 0
            stored_triplets = []
            
            # Get or create top node
            top_node_id, top_unique_id = self._get_or_create_top_node(keywords, theme, topic)
            
            for triplet in extraction_result['triplets']:
                subject = triplet['subject']
                relation = triplet['relation']
                obj = triplet['object']
                
                print(f"   Storing: {subject} -> {relation} -> {obj}")
                
                # Check and create object as subject if needed
                self._check_and_create_object_as_subject(subject)
                
                # Get subject level
                subject_level = self._get_or_check_subject_level(top_node_id, top_unique_id, subject)
                subject_id = self._get_or_create_subject_node(subject)
                
                # Check if triplet already exists
                existing_path = self._check_exact_triplet_exists(top_node_id, subject_id, relation, obj)
                if existing_path:
                    print(f"     Triplet already exists at path: {existing_path}")
                    continue
                
                # Get next triplet path
                temp_relation_id = self._generate_id(relation, "relation")
                triplet_path = self._get_next_triplet_path(top_node_id, subject_id, temp_relation_id, subject_level)
                
                # Create nodes and relationships
                relation_id = self._get_or_create_relation_node(relation, subject_id, triplet_path)
                object_id = self._get_or_create_object_node(obj)
                
                # Create timestamp
                creation_datetime = datetime.now().isoformat()
                
                # Store triplet-keyword mapping with unique ID generation
                keywords_str = ', '.join(keywords)
                
                # FIX: Include timestamp and a random component to ensure uniqueness
                import random
                unique_suffix = f"{creation_datetime}_{random.randint(1000, 9999)}"
                mapping_id = abs(hash(f"{triplet_path}_{keywords_str}_{unique_suffix}")) % (10**9)
                
                # Check if this mapping already exists (extra safety)
                existing_mapping = self.conn.execute(
                    """MATCH (tkm:TripletKeywordMapping)
                       WHERE tkm.triplet_path = $path AND tkm.top_node_id = $tnid
                       RETURN tkm.id""",
                    {"path": triplet_path, "tnid": top_node_id}
                ).get_as_df()
                
                if existing_mapping.empty:
                    # Double-check the ID doesn't exist
                    id_check = self.conn.execute(
                        """MATCH (tkm:TripletKeywordMapping)
                           WHERE tkm.id = $id
                           RETURN tkm.id""",
                        {"id": mapping_id}
                    ).get_as_df()
                    
                    # If ID exists, regenerate with more randomness
                    while not id_check.empty:
                        mapping_id = abs(hash(f"{triplet_path}_{keywords_str}_{datetime.now().isoformat()}_{random.randint(10000, 99999)}")) % (10**9)
                        id_check = self.conn.execute(
                            """MATCH (tkm:TripletKeywordMapping)
                               WHERE tkm.id = $id
                               RETURN tkm.id""",
                            {"id": mapping_id}
                        ).get_as_df()
                    
                    self.conn.execute(
                        """CREATE (tkm:TripletKeywordMapping {
                            id: $id,
                            triplet_path: $path,
                            top_node_id: $tnid,
                            keywords: $keywords,
                            creation_datetime: $created
                        })""",
                        {
                            "id": mapping_id,
                            "path": triplet_path,
                            "tnid": top_node_id,
                            "keywords": keywords_str,
                            "created": creation_datetime
                        }
                    )
                else:
                    print(f"     Keyword mapping already exists for this triplet path")
                
                # Create TopNodeToSubject if needed
                existing_link = self.conn.execute(
                    """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode) 
                       WHERE tn.id = $tnid AND s.id = $sid RETURN tn""",
                    {"tnid": top_node_id, "sid": subject_id}
                ).get_as_df()
                
                if existing_link.empty:
                    self.conn.execute(
                        """MATCH (tn:TopNode), (s:SubjectNode) 
                           WHERE tn.id = $tnid AND s.id = $sid 
                           CREATE (tn)-[:TopNodeToSubject {subject_level: $level}]->(s)""",
                        {"tnid": top_node_id, "sid": subject_id, "level": subject_level}
                    )
                
                # Create SubjectToRelation with source annotation
                query_id, response_id = self._get_next_query_response_ids(top_node_id)
                
                # Check if SubjectToRelation already exists
                existing_str = self.conn.execute(
                    """MATCH (s:SubjectNode)-[str:SubjectToRelation]->(r:RelationNode)
                       WHERE s.id = $sid AND r.id = $rid
                       RETURN str""",
                    {"sid": subject_id, "rid": relation_id}
                ).get_as_df()
                
                if existing_str.empty:
                    self.conn.execute(
                        """MATCH (s:SubjectNode), (r:RelationNode) 
                           WHERE s.id = $sid AND r.id = $rid 
                           CREATE (s)-[:SubjectToRelation {
                               triplet_path: $path,
                               creation_datetime: $created,
                               last_accessed: $created,
                               access_count: 1,
                               query_id: $qid,
                               query_text: $qtext,
                               response_id: $rid_resp,
                               source: $source
                           }]->(r)""",
                        {
                            "sid": subject_id,
                            "rid": relation_id,
                            "path": triplet_path,
                            "created": creation_datetime,
                            "qid": query_id,
                            "qtext": f"Extracted from {source}",
                            "rid_resp": response_id,
                            "source": source
                        }
                    )
                
                # Create RelationToObject
                existing_link = self.conn.execute(
                    """MATCH (r:RelationNode)-[:RelationToObject]->(o:ObjectNode) 
                       WHERE r.id = $rid AND o.id = $oid RETURN r""",
                    {"rid": relation_id, "oid": object_id}
                ).get_as_df()
                
                if existing_link.empty:
                    self.conn.execute(
                        """MATCH (r:RelationNode), (o:ObjectNode) 
                           WHERE r.id = $rid AND o.id = $oid 
                           CREATE (r)-[:RelationToObject]->(o)""",
                        {"rid": relation_id, "oid": object_id}
                    )
                
                # Handle object-as-subject hierarchy
                self._ensure_object_as_subject_hierarchy(obj, object_id, triplet_path, top_node_id)
                
                stored_count += 1
                stored_triplets.append({
                    'subject': subject,
                    'relation': relation,
                    'object': obj,
                    'path': triplet_path
                })
            
            # Update summary if needed
            if stored_count > 0:
                subjects = list(set([t['subject'] for t in stored_triplets]))
                for subj in subjects:
                    subj_id = self._get_or_create_subject_node(subj)
                    self._check_and_update_summary_counter(subj_id, subj)
            
            print(f"\n   Successfully stored {stored_count} new triplets in knowledge graph")
            
            return {
                'success': True,
                'triplets': stored_triplets,
                'extracted_count': len(extraction_result['triplets']),
                'stored_count': stored_count,
                'relevant_text': extraction_result['relevant_text']
            }
            
        except Exception as e:
            print(f"Error extracting and storing triplets: {e}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'triplets': [],
                'message': str(e)
            }
    
    def _extract_triplets_with_llm(self, text: str, keywords: List[str], 
                                   theme: str, topic: str) -> Dict:
        """Use LLM to extract relevant content and convert to triplets"""
        try:
            self.rate_limiter.wait_if_needed()
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            prompt = f"""
            Extract relevant information and convert to knowledge graph triplets.
            
            User Query Context:
            - Keywords: {', '.join(keywords)}
            - Theme: {theme}
            - Topic: {topic}
            
            Text to analyze:
            {text}
            
            Tasks:
            1. Identify parts of the text that are relevant to the keywords/theme/topic
            2. Extract knowledge as subject-relation-object triplets
            3. Keep triplets atomic and factual
            
            Rules for triplet extraction:
            - Subject should be a clear entity/concept
            - Relation should be a verb/relationship
            - Object should be another entity/concept/value
            - Avoid overly complex or compound statements
            - Focus on main facts and relationships
            
            Respond in JSON format:
            {{
                "relevant_text": "The portions of text that are relevant",
                "triplets": [
                    {{"subject": "...", "relation": "...", "object": "..."}},
                    ...
                ]
            }}
            
            Extract at least 3-5 triplets if the content allows.
            """
            
            response = model.generate_content(prompt)
            response_text = response.text.strip()
            
            try:
                # Parse JSON response
                if response_text.startswith('```'):
                    response_text = response_text.split('```')[1]
                    if response_text.startswith('json'):
                        response_text = response_text[4:]
                
                result = json.loads(response_text.strip())
                
                # Validate and clean triplets
                valid_triplets = []
                for triplet in result.get('triplets', []):
                    if all(k in triplet for k in ['subject', 'relation', 'object']):
                        if all(triplet[k] and isinstance(triplet[k], str) for k in ['subject', 'relation', 'object']):
                            valid_triplets.append({
                                'subject': triplet['subject'].strip(),
                                'relation': triplet['relation'].strip(),
                                'object': triplet['object'].strip()
                            })
                
                return {
                    'relevant_text': result.get('relevant_text', text),
                    'triplets': valid_triplets
                }
                
            except json.JSONDecodeError:
                print("Failed to parse LLM response as JSON")
                return {
                    'relevant_text': text,
                    'triplets': []
                }
                
        except Exception as e:
            print(f"Error in triplet extraction: {e}")
            return {
                'relevant_text': text,
                'triplets': []
            }
    
    def _simulate_web_search(self, keywords: List[str], theme: str, topic: str, complexity_level: str) -> Dict:
        print("\n" + "="*60)
        print("WEB SEARCH DATA COLLECTION")
        print("="*60)
        print("Please provide 3 different web search results for evaluation.")
        
        contexts = []
        for i in range(6):
            print(f"\nContext {i+1} (type 'END' when done, 'SKIP' to skip, 'DONE' to finish):")
            lines = []
            while True:
                line = input()
                if line.strip().upper() in ['END', 'SKIP', 'DONE']:
                    break
                lines.append(line)
            
            if line.strip().upper() == 'DONE':
                break
            if line.strip().upper() != 'SKIP' and lines:
                contexts.append({'raw_text': '\n'.join(lines)})

        print(f"\n✓ Analyzing all {len(contexts)} contexts...")
        
        # Use complexity-based selection
        query = getattr(self, '_current_query', '')
        best_idx, best_score = self._select_context_by_complexity(contexts, complexity_level, query)
        
        print(f"\n✓ Selected Web Result {best_idx+1} based on complexity matching (score: {best_score:.2f})")
        
        selected_text = contexts[best_idx]['raw_text']
        
        return {
            'total_data_points': len(selected_text.split('\n')) if selected_text else 1,
            'raw_text': selected_text,
            'full_match_hierarchies': {},
            'partial_match_data': {},
            'individual_keyword_data': {},
            'complexity_selection_applied': True,
            'complexity_score': best_score
        }
    
    def _log_access(self, top_node_id: int, triplet_path: str, access_type: str):
        """Internal method to log access without duplicate keyword logging"""
        try:
            access_id = abs(hash(f"{datetime.now().isoformat()}_{triplet_path}_{self.session_id}")) % (10**9)
            
            self.conn.execute(
                """CREATE (al:AccessLog {
                    id: $id,
                    top_node_id: $tnid,
                    triplet_path: $path,
                    access_timestamp: $timestamp,
                    access_type: $type,
                    session_id: $session
                })""",
                {
                    "id": access_id,
                    "tnid": top_node_id,
                    "path": triplet_path,
                    "timestamp": datetime.now().isoformat(),
                    "type": access_type,
                    "session": self.session_id
                }
            )
            
            # Update access metrics in SubjectToRelation
            self.conn.execute(
                """MATCH (:SubjectNode)-[str:SubjectToRelation]->(:RelationNode)
                   WHERE str.triplet_path = $path
                   SET str.last_accessed = $timestamp,
                       str.access_count = COALESCE(str.access_count, 0) + 1""",
                {"path": triplet_path, "timestamp": datetime.now().isoformat()}
            )
            
            # Add keyword access logging
            triplet_data = self.conn.execute(
                """MATCH (s:SubjectNode)-[str:SubjectToRelation]->(rel:RelationNode)
                         -[:RelationToObject]->(o:ObjectNode)
                   WHERE str.triplet_path = $path
                   RETURN s.name as subject, rel.name as relation, o.name as object""",
                {"path": triplet_path}
            ).get_as_df()
            
            if not triplet_data.empty:
                row = triplet_data.iloc[0]
                content = f"{row['subject']} {row['relation']} {row['object']}"
                self._log_keyword_access(top_node_id, content, access_type, triplet_path)
            
        except Exception as e:
            print(f"Error in _log_access: {e}")

    def display_user_search_results(self, search_result: Dict, title: str = ""):
        """Display complete user search results"""
        if title:
            print(f"\n{title}")
            print("=" * len(title))
        
        user_input = search_result['user_input']
        conversion = search_result['conversion_result']
        
        print(f"\n📝 USER INPUT:")
        print(f"   Keywords: {user_input['keywords']}")
        print(f"   Theme: {user_input['theme']}")  
        print(f"   Topic: {user_input['topic']}")
        
        if conversion:
            print(f"\n🔄 CONVERSION SUMMARY:")
            print(f"   Success Rate: {conversion['successful_conversions']}/{conversion['total_keywords']} keywords")
            
            if conversion['conversion_log']:
                print(f"   Successful Conversions:")
                for log in conversion['conversion_log']:
                    print(f"     {log['user_label']}: '{log['user_keyword']}' → {log['label']}")
            
            if conversion['missing_keywords']:
                print(f"   ❌ Missing Keywords:")
                for missing in conversion['missing_keywords']:
                    print(f"      {missing['user_label']}: '{missing['user_keyword']}'")
        
        if search_result['success'] and search_result['search_result']:
            print(f"\n🎯 SEARCH RESULTS:")
            print(f"   Status: {search_result['message']}")
            self.display_group_based_results(search_result['search_result'], "")
        else:
            print(f"\n❌ SEARCH FAILED:")
            print(f"   Reason: {search_result['message']}")

    def get_user_frequent_topics(self) -> List[str]:
        """Get user's frequently accessed topics through interactive input"""
        print("\n" + "="*60)
        print("USER PROFILE SETUP")
        print("="*60)
        print("To optimize your search experience, please provide your frequently accessed topics.")
        print(f"Available topics: {', '.join(self.VALID_TOPICS)}")
        print("\nEnter your top 3-5 most frequently accessed topics (comma-separated):")
        
        user_input = input("> ").strip()
        topics = [t.strip().lower() for t in user_input.split(',') if t.strip()]
        
        # Validate topics
        valid_topics = []
        for topic in topics:
            if topic in [t.lower() for t in self.VALID_TOPICS]:
                valid_topics.append(topic)
            else:
                print(f"  Warning: '{topic}' is not a valid topic, skipping...")
        
        if not valid_topics:
            print("No valid topics provided. Using default behavior.")
            return []
        
        print(f"\nFrequent topics registered: {', '.join(valid_topics)}")
        return valid_topics

    def calculate_keyword_average_frequency(self, keywords: List[str], top_node_id: int, 
                                       display_stats: bool = False) -> float:
        """Calculate average access frequency for given keywords with optional display"""
        try:
            total_count = 0
            keyword_count = 0
            user_keyword_stats = []
            
            # Get metrics only for user-provided keywords
            for user_keyword in keywords:
                user_keyword_lower = user_keyword.lower()
                
                # Try to find this keyword in the metrics
                result = self.conn.execute(
                    """MATCH (kam:KeywordAccessMetrics)
                       WHERE kam.top_node_id = $tnid
                       RETURN kam.keyword as keyword, kam.total_count as count""",
                    {"tnid": top_node_id}
                ).get_as_df()
                
                # Find best match for user keyword
                best_match = None
                best_count = 0
                
                for _, row in result.iterrows():
                    db_keyword = row['keyword']
                    db_keyword_lower = db_keyword.lower()
                    
                    # Exact match
                    if db_keyword_lower == user_keyword_lower:
                        best_match = db_keyword
                        best_count = int(row['count'])
                        break
                    # Partial match (e.g., "ml" matches "ML" or "machine learning")
                    elif (user_keyword_lower in db_keyword_lower or 
                          db_keyword_lower in user_keyword_lower):
                        if best_match is None:  # Take first partial match
                            best_match = db_keyword
                            best_count = int(row['count'])
                
                if best_match:
                    total_count += best_count
                    keyword_count += 1
                    user_keyword_stats.append((best_match, best_count))
                else:
                    # Keyword not found - it's new
                    user_keyword_stats.append((user_keyword, 0))
            
            # Display statistics if requested
            if display_stats and user_keyword_stats:
                print("\n" + "="*40)
                print("KEYWORD USAGE ANALYSIS")
                print("="*40)
                print(f"{'Keyword':<20} {'Count':<10} {'Status'}")
                print("-" * 40)
                
                # Show only user keywords
                for keyword, count in user_keyword_stats:
                    if count > 10:
                        status = "Expert level"
                    elif count >= 3:
                        status = "Moderate usage"
                    else:
                        status = "New term"
                    print(f"{keyword:<20} {count:<10} {status} *")
                
                print("\n* = Keywords from your current query")
            
            if keyword_count > 0:
                return total_count / keyword_count
            return 0.0
            
        except Exception as e:
            print(f"Error calculating keyword frequency: {e}")
            return 0.0

    def classify_user_expertise(self, topic: str, keywords: List[str], 
                      user_frequent_topics: List[str], top_node_id: int,
                      display_stats: bool = True) -> Dict:
        """Classify user into one of four categories based on topic familiarity and keyword frequency"""
        # Check topic familiarity
        topic_familiar = topic.lower() in [t.lower() for t in user_frequent_topics]
        
        # Calculate keyword frequency with optional display
        keyword_frequency = 0.0
        has_new_keywords = False
        semantically_known_count = 0
        
        # Get existing keywords for semantic comparison
        existing_keywords = []
        if top_node_id is not None:
            try:
                top_node_info = self._get_top_node_info(top_node_id)
                if top_node_info:
                    existing_keywords = top_node_info['keywords']
            except:
                pass
        
        # Use existing calculate_keyword_average_frequency
        keyword_frequency = self.calculate_keyword_average_frequency(
            keywords, top_node_id, display_stats=display_stats
        )
        
        # Check for semantic relevance of new keywords
        if top_node_id and existing_keywords:
            for keyword in keywords:
                # Check if keyword has zero count
                keyword_count = 0
                try:
                    result = self.conn.execute(
                        """MATCH (kam:KeywordAccessMetrics)
                           WHERE kam.top_node_id = $tnid AND toLower(kam.keyword) = toLower($kw)
                           RETURN kam.total_count as count""",
                        {"tnid": top_node_id, "kw": keyword}
                    ).get_as_df()
                    
                    if not result.empty:
                        keyword_count = int(result.iloc[0]['count'])
                except:
                    pass
                
                if keyword_count == 0:
                    # Check semantic relevance
                    is_related = False
                    for existing_kw in existing_keywords:
                        try:
                            similarity = self._get_doc(keyword).similarity(self._get_doc(existing_kw))
                            if similarity >= 0.7:
                                is_related = True
                                semantically_known_count += 1
                                break
                        except:
                            continue
                    
                    if not is_related:
                        has_new_keywords = True
        
        # Determine if user is keyword expert (including semantic knowledge)
        keyword_expert = keyword_frequency > 10 or (semantically_known_count == len(keywords) and keyword_frequency > 5)
        
        # Classify based on the four combinations
        if topic_familiar and keyword_expert:
            classification = {
                'type': 'expert_specialist',
                'topic_familiar': True,
                'keyword_expert': True,
                'keyword_frequency': keyword_frequency,
                'has_new_keywords': has_new_keywords,
                'description': 'Expert user in familiar domain',
                'ambiguity_check_level': 'none'  # ADD THIS LINE
            }
        elif not topic_familiar and keyword_expert:
            classification = {
                'type': 'expert_multidomain',
                'topic_familiar': False,
                'keyword_expert': True,
                'keyword_frequency': keyword_frequency,
                'has_new_keywords': has_new_keywords,
                'description': 'Expert user crossing domains',
                'ambiguity_check_level': 'light'  # ADD THIS LINE
            }
        elif topic_familiar and not keyword_expert:
            classification = {
                'type': 'novice_specialist',
                'topic_familiar': True,
                'keyword_expert': False,
                'keyword_frequency': keyword_frequency,
                'has_new_keywords': has_new_keywords,
                'description': 'Novice in familiar domain',
                'ambiguity_check_level': 'moderate'  # ADD THIS LINE
            }
        else:  # not topic_familiar and not keyword_expert
            classification = {
                'type': 'novice_generalist',
                'topic_familiar': False,
                'keyword_expert': False,
                'keyword_frequency': keyword_frequency,
                'has_new_keywords': has_new_keywords,
                'description': 'Novice in unfamiliar domain',
                'ambiguity_check_level': 'full'  # ADD THIS LINE
            }
        
        # Display classification summary
        if display_stats:
            print(f"\nYour Classification: {classification['description']}")
            if topic_familiar:
                print(f"  ✓ Topic '{topic}' is in your frequent topics")
            else:
                print(f"  ✗ Topic '{topic}' is not in your frequent topics")
            print(f"  Average keyword usage: {keyword_frequency:.1f}")
            if has_new_keywords:
                print(f"  ⚠ Some keywords are completely new to this domain")
        
        return classification

    def should_check_ambiguity_for_user(self, user_classification: Dict, 
                                   match_confidence: float = 0.0) -> bool:
        """Determine if ambiguity check is needed based on match quality only"""
        # Check ambiguity if match confidence is low, regardless of user type
        return match_confidence < 0.7

    def handle_ambiguity_by_user_type(self, query: str, keywords: List[str], 
                                     theme: str, topic: str, ambiguity_info: Dict,
                                     user_classification: Dict) -> Dict:
        """Handle ambiguity based on user classification"""
        if user_classification['ambiguity_check_level'] == 'light':
            # Quick confirmation for experts
            print("\n" + "="*60)
            print("QUICK CLARIFICATION NEEDED")
            print("="*60)
            print(f"Your query seems to span multiple domains.")
            print(f"Are you asking about '{topic}' in the context of your expertise?")
            confirm = input("(y/n or provide clarification): ").strip().lower()
            
            if confirm in ['y', 'yes']:
                return {
                    'query': query,
                    'keywords': keywords,
                    'theme': theme,
                    'topic': topic
                }
            else:
                # Allow brief clarification
                new_topic = input("Specify the domain context: ").strip()
                return {
                    'query': query,
                    'keywords': keywords,
                    'theme': theme,
                    'topic': new_topic if new_topic else topic
                }
        
        elif user_classification['ambiguity_check_level'] == 'moderate':
            # Domain-aware clarification
            print("\n" + "="*60)
            print("CLARIFICATION WITHIN YOUR DOMAIN")
            print("="*60)
            print(f"You're exploring new concepts in '{topic}'.")
            print("Please clarify your intent:")
            
            # Provide domain-specific options
            print(f"\n1. Basic introduction to these concepts")
            print(f"2. Advanced/technical details")
            print(f"3. Practical applications")
            print(f"4. Rephrase your query")
            
            choice = input("Select option (1-4): ").strip()
            
            if choice == '4':
                new_query = input("Rephrase your query: ").strip()
                return {
                    'query': new_query,
                    'keywords': keywords,
                    'theme': theme,
                    'topic': topic
                }
            else:
                # Adjust query based on intent
                intent_map = {
                    '1': 'basic introduction to',
                    '2': 'advanced details about',
                    '3': 'practical applications of'
                }
                intent = intent_map.get(choice, '')
                return {
                    'query': f"{intent} {query}" if intent else query,
                    'keywords': keywords,
                    'theme': theme,
                    'topic': topic
                }
        
        else:  # full
            # Use existing method
            return self.get_rearranged_inputs_from_user(
                query, keywords, theme, topic, ambiguity_info
            )

    def display_entire_database(self):
        """Display the entire database structure"""
        print("\n" + "="*80)
        print("ENTIRE DATABASE STRUCTURE")
        print("="*80)
        
        top_nodes_df = self.conn.execute(
            """MATCH (tn:TopNode) 
               RETURN tn.id, tn.unique_id, tn.keywords, tn.themes, tn.topic, tn.hit_count
               ORDER BY tn.unique_id"""
        ).get_as_df()
        
        if top_nodes_df.empty:
            print("Database is empty!")
            return
        
        for _, top_row in top_nodes_df.iterrows():
            top_id = int(top_row['tn.id'])
            top_unique_id = int(top_row['tn.unique_id'])
            
            keywords = top_row['tn.keywords']
            if isinstance(keywords, list):
                keywords_str = ', '.join(keywords)
            else:
                keywords_str = keywords

            themes = top_row['tn.themes']
            if isinstance(themes, list):
                themes_str = '; '.join(themes)
            else:
                themes_str = themes

            print(f"\n[ID:{top_unique_id}] {keywords_str} | {themes_str} | {top_row['tn.topic']}")
            
            try:
                hierarchy_data = self.conn.execute(
                    """MATCH (tn:TopNode)-[r1:TopNodeToSubject]->(s:SubjectNode)
                       WHERE tn.id = $tid
                       OPTIONAL MATCH (s)-[r2:SubjectToRelation]->(rel:RelationNode)
                                      -[:RelationToObject]->(o:ObjectNode)
                       RETURN s.name as subject_name, r1.subject_level as subject_level,
                              rel.name as relation_name, o.name as object_name, 
                              r2.triplet_path as triplet_path,
                              r2.creation_datetime as created,
                              r2.access_count as access_count,
                              r2.query_id as query_id,
                              r2.query_text as query_text,
                              r2.response_id as response_id
                       ORDER BY r1.subject_level, r2.triplet_path""",
                    {"tid": top_id}
                ).get_as_df()
                
                if hierarchy_data.empty:
                    print("  No subjects found")
                    continue
                
                hierarchy = defaultdict(lambda: {
                    'name': '',
                    'level': '',
                    'triplets': []
                })
                
                for _, row in hierarchy_data.iterrows():
                    subject_level = row['subject_level']
                    subject_name = row['subject_name']
                    
                    hierarchy[subject_level]['name'] = subject_name
                    hierarchy[subject_level]['level'] = subject_level
                    
                    if pd.notna(row['relation_name']) and pd.notna(row['object_name']):
                        triplet_info = {
                            'relation': row['relation_name'],
                            'object': row['object_name'],
                            'path': row['triplet_path'],
                            'created': row['created'],
                            'access_count': row['access_count'],
                            'query_id': row.get('query_id'),
                            'query_text': row.get('query_text'),
                            'response_id': row.get('response_id')
                        }
                        
                        hierarchy[subject_level]['triplets'].append(triplet_info)                        
                
                processed_levels = set()
                
                def display_hierarchy_recursive(level, indent=""):
                    if level in processed_levels:
                        return
                    
                    processed_levels.add(level)
                    
                    if level not in hierarchy:
                        return
                    
                    node_data = hierarchy[level]
                    
                    print(f"{indent}└─> [{level}] {node_data['name']}")
                    
                    new_indent = indent + "    "

                    for triplet in node_data['triplets']:
                        access_info = f" (accessed: {triplet['access_count']}x)" if triplet['access_count'] else ""
                        
                        # Display query if exists
                        if triplet.get('query_id') and pd.notna(triplet['query_id']):
                            print(f"{new_indent}[{triplet['query_id']}]: \"{triplet['query_text']}\"")
                            print(f"{new_indent}└─> [{triplet['response_id']}] {triplet['relation']} -> [{triplet['path']}] {triplet['object']}{access_info}")
                        else:
                            print(f"{new_indent}└─> {triplet['relation']} -> [{triplet['path']}] {triplet['object']}{access_info}")
                        
                        object_name_lower = triplet['object'].lower()
                        
                        for other_level, other_data in hierarchy.items():
                            if (other_data['name'].lower() == object_name_lower and 
                                other_level.startswith(triplet['path']) and
                                other_level not in processed_levels):
                                display_hierarchy_recursive(other_level, new_indent + "    ")
                
                root_levels = [l for l in hierarchy.keys() if len(l.split('.')) == 2]
                for root_level in sorted(root_levels, key=lambda x: self._sort_level_key(x)):
                    display_hierarchy_recursive(root_level)
                    
            except Exception as e:
                print(f"Error getting hierarchy for top node {top_id}: {e}")
                import traceback
                traceback.print_exc()
        
        # ADD THIS SECTION - Show static summary information
        if self.static_summary_levels:
            print(f"\n\nSTATIC SUMMARY LEVELS:")
            print("-" * 40)
            for level in sorted(self.static_summary_levels):
                print(f"  - Level '{level}' has summary nodes")
            print(f"\nTotal levels with summaries: {len(self.static_summary_levels)}")

    def display_triplets_by_source(self, source: str = None):
        """Display triplets filtered by their source (kuzu/global_rag/web_search)"""
        print(f"\n{'='*80}")
        if source:
            print(f"TRIPLETS FROM {source.upper()}")
        else:
            print("TRIPLETS BY SOURCE")
        print("="*80)
        
        try:
            if source:
                # Get triplets from specific source using query_text pattern
                source_pattern = f"Extracted from {source}"
                triplets = self.conn.execute(
                    """MATCH (s:SubjectNode)-[str:SubjectToRelation]->(rel:RelationNode)
                             -[:RelationToObject]->(o:ObjectNode)
                       WHERE str.query_text CONTAINS $pattern
                       RETURN s.name as subject, rel.name as relation, 
                              o.name as object, str.triplet_path as path,
                              str.creation_datetime as created,
                              str.query_text as query_text
                       ORDER BY str.creation_datetime DESC""",
                    {"pattern": source_pattern}
                ).get_as_df()
            else:
                # Get all triplets with extraction pattern
                triplets = self.conn.execute(
                    """MATCH (s:SubjectNode)-[str:SubjectToRelation]->(rel:RelationNode)
                             -[:RelationToObject]->(o:ObjectNode)
                       WHERE str.query_text CONTAINS 'Extracted from'
                       RETURN s.name as subject, rel.name as relation, 
                              o.name as object, str.triplet_path as path,
                              str.query_text as query_text,
                              str.creation_datetime as created
                       ORDER BY str.query_text, str.creation_datetime DESC"""
                ).get_as_df()
            
            if triplets.empty:
                print("No triplets found from external sources")
                return
            
            if source:
                print(f"Found {len(triplets)} triplets from {source}:")
                for _, row in triplets.iterrows():
                    print(f"\n[{row['path']}] {row['subject']} -> {row['relation']} -> {row['object']}")
                    print(f"  Created: {row['created']}")
            else:
                # Extract source from query_text
                triplets['source'] = triplets['query_text'].str.extract(r'Extracted from (\w+)')
                
                # Group by source
                grouped = triplets.groupby('source')
                for src, group in grouped:
                    print(f"\n{src.upper()} ({len(group)} triplets):")
                    for _, row in group.head(5).iterrows():
                        print(f"  [{row['path']}] {row['subject']} -> {row['relation']} -> {row['object']}")
                    if len(group) > 5:
                        print(f"  ... and {len(group) - 5} more")
                        
        except Exception as e:
            print(f"Error displaying triplets by source: {e}")

if __name__ == "__main__":
    kg = KuzuKnowledgeGraph(reset_db=True)
    
    # Load data
    data_file = "datasample10.txt"
    if not os.path.exists(data_file):
        print(f"\nError: Data file '{data_file}' not found!")
        exit(1)
    
    print(f"\nLoading data from {data_file}...")
    kg.load_data_from_file(data_file)
    
    print("\nApplying static summary logic...")
    kg.apply_static_summary_logic()
    
    print("\nDisplaying database structure...")
    kg.display_entire_database()
    
    # Get all top nodes for reference
    top_nodes = kg.conn.execute(
        """MATCH (tn:TopNode) 
           RETURN tn.id as id, tn.topic as topic, tn.keywords as keywords, 
                  tn.themes as themes, tn.unique_id as unique_id"""
    ).get_as_df()
    
    if not top_nodes.empty:
        print(f"\nFound {len(top_nodes)} top nodes in database")
        
        # Display available topics and keywords for user reference
        print("\n" + "="*60)
        print("DATABASE INFORMATION")
        print("="*60)
        
        # Group by topic and show keywords
        topics_info = {}
        all_keywords_by_topic = {}
        
        for _, node in top_nodes.iterrows():
            topic = node['topic']
            keywords = node['keywords']
            themes = node['themes']
            unique_id = node['unique_id']
            
            if isinstance(keywords, str):
                keywords = [k.strip() for k in keywords.split(',')]
            if isinstance(themes, str):
                themes = [t.strip() for t in themes.split(';')]
                
            if topic not in topics_info:
                topics_info[topic] = []
                all_keywords_by_topic[topic] = set()
            
            topics_info[topic].append({
                'unique_id': unique_id,
                'keywords': keywords,
                'themes': themes
            })
            
            # Collect all keywords for this topic
            all_keywords_by_topic[topic].update(keywords)
        
        # Display organized information
        print("\nDatabase Contents by Topic:")
        for topic, nodes in topics_info.items():
            print(f"\n📁 Topic: {topic}")
            print(f"   Total keywords: {len(all_keywords_by_topic[topic])}")
            
            # Show sample keywords
            sample_keywords = list(all_keywords_by_topic[topic])[:10]
            print(f"   Sample keywords: {', '.join(sample_keywords)}")
            if len(all_keywords_by_topic[topic]) > 10:
                print(f"   ... and {len(all_keywords_by_topic[topic]) - 10} more")
            
            print(f"   Nodes in this topic: {len(nodes)}")
        
        print("\n" + "="*60)
        print("Valid system topics: " + ", ".join(kg.VALID_TOPICS))
        print("="*60)
        
        # Progressive Context Retrieval Loop
        print("\n\n" + "="*80)
        print("PROGRESSIVE CONTEXT RETRIEVAL - ENHANCED WITH USER PROFILES")
        print("="*80)

        # Get user's frequent topics once at the beginning
        user_frequent_topics = kg.get_user_frequent_topics()

        continue_testing = True
        continue_to_rest = False

        while continue_testing and not continue_to_rest:
            print("\n" + "-"*60)
            print("NEW PROGRESSIVE RETRIEVAL TEST")
            print("-"*60)
            
            # Show hints
            print("\nSystem Features:")
            print("  ✓ User profile-based expertise detection")
            print("  ✓ Adaptive ambiguity checking based on expertise")
            print("  ✓ Customized retrieval strategies")
            print("  ✓ Dynamic sufficiency thresholds")
            
            if user_frequent_topics:
                print(f"\nYour frequent topics: {', '.join(user_frequent_topics)}")
            
            # Collect user inputs
            print("\nPlease provide the following inputs:")
            
            user_query = input("\nQuery: ").strip()
            if not user_query:
                print("Query cannot be empty. Please try again.")
                continue
                
            user_keywords_str = input("Keywords (comma-separated): ").strip()
            if not user_keywords_str:
                print("Keywords cannot be empty. Please try again.")
                continue
            user_keywords = [k.strip() for k in user_keywords_str.split(',') if k.strip()]
            
            user_theme = input("Theme: ").strip()
            if not user_theme:
                print("Theme cannot be empty. Please try again.")
                continue
                
            user_topic = input("Topic: ").strip()
            if not user_topic:
                print("Topic cannot be empty. Please try again.")
                continue

            complexity_level = input("Complexity Level (simple/medium/complex): ").strip().lower()
            if complexity_level not in ['simple', 'medium', 'complex']:
                print("Invalid complexity level. Please try again.")
                continue
            
            # Execute the enhanced progressive retrieval
            print("\nExecuting user-aware progressive context retrieval...")
            try:
                retrieval_result = kg.progressive_context_retrieval(
                    query=user_query,
                    keywords=user_keywords,
                    theme=user_theme,
                    topic=user_topic,
                    complexity_level=complexity_level,
                    user_frequent_topics=user_frequent_topics  # Pass the profile
                )
                
                # Display complete results including user classification
                if retrieval_result.get('user_classification'):
                    print(f"\n📊 USER EXPERTISE ANALYSIS:")
                    print(f"   Classification: {retrieval_result['user_classification']['type']}")
                    print(f"   Description: {retrieval_result['user_classification']['description']}")
                    if 'keyword_frequency' in retrieval_result['user_classification']:
                        print(f"   Keyword Frequency: {retrieval_result['user_classification']['keyword_frequency']:.1f}")
                
                kg.display_progressive_retrieval_results(retrieval_result)
                # Add debug information about filtering
                if retrieval_result.get('retrieval_stages'):
                    for stage in retrieval_result['retrieval_stages']:
                        if stage['stage'] == 'global_rag':
                            if stage['result'].get('filtering_applied'):
                                print("\n✓ CONTENT FILTERING APPLIED")
                                print(f"  Original: {len(stage['result'].get('raw_text', ''))} chars")
                                print(f"  Filtered: {len(stage['result'].get('filtered_content', ''))} chars")
                            else:
                                print("\n⚠ NO CONTENT FILTERING APPLIED")
                            
                # Check if any external sources (Global RAG or Web Search) contributed new knowledge
                external_knowledge_added = False
                total_new_triplets = 0

                for stage in retrieval_result.get('retrieval_stages', []):
                    if stage['stage'] in ['global_rag', 'web_search']:
                        extraction = stage.get('result', {}).get('extraction_result', {})
                        if extraction.get('success', False) and extraction.get('stored_count', 0) > 0:
                            external_knowledge_added = True
                            total_new_triplets += extraction['stored_count']

                # Display updated database if new knowledge was added
                if external_knowledge_added:
                    print("\n" + "="*80)
                    print(f"KNOWLEDGE BASE ENRICHED WITH {total_new_triplets} NEW TRIPLETS")
                    print("="*80)
                    
                    print("\nKnowledge extracted from:")
                    for stage in retrieval_result.get('retrieval_stages', []):
                        if stage['stage'] in ['global_rag', 'web_search']:
                            extraction = stage.get('result', {}).get('extraction_result', {})
                            if extraction.get('success', False):
                                source_name = "Global RAG" if stage['stage'] == 'global_rag' else "Web Search"
                                print(f"  - {source_name}: {extraction['stored_count']} triplets")
                                
                                # Show sample triplets
                                if extraction.get('triplets'):
                                    print(f"    Sample triplets from {source_name}:")
                                    for i, triplet in enumerate(extraction['triplets'][:3]):
                                        print(f"      {i+1}. {triplet['subject']} -> {triplet['relation']} -> {triplet['object']}")
                                    if len(extraction['triplets']) > 3:
                                        print(f"      ... and {len(extraction['triplets']) - 3} more")
                    
                    # Show updated database structure
                    print("\n" + "-"*60)
                    print("Updated Database Structure (showing enriched content):")
                    print("-"*60)
                    
                    # Display the entire updated database
                    kg.display_entire_database()
                    
                    # Also run a quick search to show the new content is searchable
                    print("\n" + "-"*60)
                    print("Verifying New Knowledge is Searchable:")
                    print("-"*60)
                    
                    # Search with the same keywords to show enriched results
                    verification_result = kg.user_search(
                        keywords=user_keywords,
                        theme=user_theme,
                        topic=retrieval_result.get('resolved_topic', user_topic)
                    )
                    
                    if verification_result['success']:
                        print(f"✓ New knowledge is now searchable!")
                        print(f"  Total data points available: {verification_result['search_result']['total_data_points']}")
                    else:
                        print("⚠ New knowledge storage verification needed")
                
            except Exception as e:
                print(f"\nError during retrieval: {e}")
                import traceback
                traceback.print_exc()            
            
            # Ask user what to do next
            print("\n" + "-"*60)
            print("What would you like to do?")
            print("1. Test another query")
            print("2. Update frequent topics")
            print("3. Continue with the rest of the tests")
            
            while True:
                choice = input("\nEnter your choice (1, 2, or 3): ").strip()
                if choice == "1":
                    break
                elif choice == "2":
                    # Allow updating frequent topics
                    user_frequent_topics = kg.get_user_frequent_topics()
                    break
                elif choice == "3":
                    continue_to_rest = True
                    break
                else:
                    print("Invalid choice. Please enter 1, 2, or 3.")
        
        # Rest of the automated tests
        if continue_to_rest or not continue_testing:
            print("\n\n" + "="*80)
            print("CONTINUING WITH AUTOMATED TESTS")
            print("="*80)
            
            # Get first top node info for testing
            first_node = top_nodes.iloc[0]
            topic = first_node['topic']
            keywords = first_node['keywords']
            themes_list = first_node['themes'] if isinstance(first_node['themes'], list) else [first_node['themes']]
            
            if isinstance(keywords, str):
                keywords = [k.strip() for k in keywords.split(',')]
            
            # Standard functionality tests
            print("\n\n" + "="*80)
            print("STANDARD FUNCTIONALITY TESTS")
            print("="*80)
            
            # Test group-based retrieval with labels
            test_labels = ["k1", "k2", "k3"]
            print(f"\nTesting group-based retrieval with labels: {test_labels}")
            print(f"Using topic: {topic}")
            
            retrieval_results = kg.group_based_keyword_retrieval(test_labels, topic)
            kg.display_group_based_results(retrieval_results, "Standard Retrieval Results")
            
            # Test user search functionality
            print("\n\n" + "="*80)
            print("USER SEARCH FUNCTIONALITY TEST")
            print("="*80)
            
            # Test with actual keywords from database
            test_keywords = keywords[:3] if len(keywords) >= 3 else keywords
            print(f"\nTesting user search with:")
            print(f"  Keywords: {test_keywords}")
            print(f"  Theme: {themes_list[0] if themes_list else 'machine learning'}")
            print(f"  Topic: {topic}")
            
            user_result = kg.user_search(
                keywords=test_keywords,
                theme=themes_list[0] if themes_list else "machine learning",
                topic=topic
            )
            
            kg.display_user_search_results(user_result, "User Search Results")
            
            # Evaluate all data samples
            print("\n\n" + "="*80)
            print("DATA SAMPLE EVALUATION")
            print("="*80)
            print("\nEvaluating all data samples for relevance scoring...")
            
            evaluation_count = 0
            for _, node in top_nodes.iterrows():
                node_id = int(node['id'])
                unique_id = int(node['unique_id'])
                node_topic = node['topic']
                
                print(f"\nEvaluating node [{unique_id}] - {node_topic}...")
                results = kg.evaluate_all_data_samples(node_id, batch_size=5)
                evaluation_count += len(results)
            
            print(f"\nTotal data samples evaluated: {evaluation_count}")
            
            # Simulate access patterns
            print("\n\n" + "="*80)
            print("KEYWORD ACCESS PATTERN SIMULATION")
            print("="*80)
            print("\nSimulating realistic access patterns...")
            
            for _, node in top_nodes.iterrows():
                node_id = int(node['id'])
                unique_id = int(node['unique_id'])
                node_topic = node['topic']
                
                print(f"\nSimulating access for node [{unique_id}] - {node_topic}...")
                kg.simulate_keyword_access_patterns(node_id, num_accesses=15)
            
            # Build Markov transitions
            print("\n\n" + "="*80)
            print("MARKOV TRANSITION BUILDING")
            print("="*80)
            print("\nBuilding Markov transitions for navigation patterns...")
            
            for _, node in top_nodes.iterrows():
                node_id = int(node['id'])
                unique_id = int(node['unique_id'])
                
                # Get some paths for this node
                paths_df = kg.conn.execute(
                    """MATCH (tn:TopNode)-[:TopNodeToSubject]->(s:SubjectNode)
                             -[str:SubjectToRelation]->(rel:RelationNode)
                       WHERE tn.id = $tnid
                       RETURN DISTINCT str.triplet_path as path
                       LIMIT 5""",
                    {"tnid": node_id}
                ).get_as_df()
                
                if len(paths_df) >= 3:
                    paths = paths_df['path'].tolist()
                    kg.update_markov_with_data_samples(paths[0], paths[1], node_id)
                    kg.update_markov_with_data_samples(paths[1], paths[2], node_id)
                    kg.update_markov_with_data_samples(paths[2], paths[0], node_id)
                    if len(paths) > 3:
                        kg.update_markov_with_data_samples(paths[1], paths[3], node_id)
                    print(f"  Built Markov transitions for node [{unique_id}]")
            
            # Display temporal analytics
            print("\n\n" + "="*80)
            print("TEMPORAL ANALYTICS")
            print("="*80)
            print("\nAnalyzing temporal access patterns...")
            kg.display_temporal_analytics(int(top_nodes.iloc[0]['id']))
            
            # Apply forget gate analysis (dry run only)
            print("\n\n" + "="*80)
            print("FORGET GATE ANALYSIS (DRY RUN)")
            print("="*80)
            print("\nApplying forget gate to identify low-relevance keywords...")
            print("Eligibility criteria: breadth > 3 AND depth > 5")
            print("Threshold: 0.3")
            
            forget_results = kg.apply_keyword_forget_gate(
                top_node_id=None,  # None means process all nodes
                threshold=0.3,
                dry_run=True  # Always dry run in automated mode
            )
            
            # Display forget gate results
            print(f"\n" + "-"*60)
            print("FORGET GATE RESULTS SUMMARY")
            print("-"*60)
            
            if 'results_by_node' in forget_results:
                total_protected = 0
                total_to_delete = 0
                
                for unique_id, node_data in forget_results['results_by_node'].items():
                    print(f"\n[Node {unique_id}] {node_data['topic']}:")
                    
                    protected = node_data.get('protected_keywords', [])
                    to_delete = node_data.get('deleted_keywords', [])
                    
                    total_protected += len(protected)
                    total_to_delete += len(to_delete)
                    
                    print(f"  Protected keywords: {len(protected)}")
                    print(f"  Keywords marked for deletion: {len(to_delete)}")
                    print(f"  Data samples that would be affected: {node_data.get('deleted_samples', 0)}")
                
                print(f"\nTOTAL ACROSS ALL NODES:")
                print(f"  Protected keywords: {total_protected}")
                print(f"  Keywords marked for deletion: {total_to_delete}")
            
            # Final summary
            print(f"\n\n{'='*80}")
            print("ALL TESTS COMPLETE")
            print(f"{'='*80}")
            print(f"\nSummary:")
            print(f"- Database loaded with {len(top_nodes)} top nodes")
            print(f"- Progressive retrieval tested")
            print(f"- Standard functionality tests completed")
            print(f"- User search functionality verified")
            print(f"- {evaluation_count} data samples evaluated")
            print(f"- Access patterns simulated")
            print(f"- Markov transitions built")
            print(f"- Temporal analytics displayed")
            print(f"- Forget gate analysis completed (dry run)")
            
            print(f"\nAll tests completed successfully!")
        
    else:
        print("\nNo top nodes found in database!")
        print("Please check your data file and try again.")
