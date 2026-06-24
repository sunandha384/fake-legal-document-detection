import pymongo
import json
from datetime import datetime
import uuid
import os
from bson.objectid import ObjectId
import gridfs

class DatabaseManager:
    def __init__(self, connection_string=None, database_name=None):
        """
        Initialize MongoDB connection
        """
        if connection_string is None:
            connection_string = os.getenv('MONGODB_CONNECTION_STRING', 'mongodb://localhost:27017/')
        
        if database_name is None:
            database_name = os.getenv('DATABASE_NAME', 'legal_docs_db')
        
        try:
            self.client = pymongo.MongoClient(connection_string)
            self.db = self.client[database_name]
            self.fs = gridfs.GridFS(self.db)
            
            # Test connection
            self.client.admin.command('ismaster')
            print("Connected to MongoDB successfully")
            
        except Exception as e:
            print(f"MongoDB connection failed: {str(e)}")
            self.client = None
            self.db = None
            self.fs = None
    
    def is_connected(self):
        """Check if database is connected"""
        return self.client is not None and self.db is not None
    
    def create_indexes(self):
        """Create database indexes for better performance"""
        if not self.is_connected():
            return False
        
        try:
            # Document collection indexes
            self.db.documents.create_index([("document_id", 1)], unique=True)
            self.db.documents.create_index([("upload_time", -1)])
            self.db.documents.create_index([("prediction", 1)])
            self.db.documents.create_index([("risk_level", 1)])
            
            # Analysis results indexes
            self.db.analysis_results.create_index([("document_id", 1)], unique=True)
            self.db.analysis_results.create_index([("analysis_timestamp", -1)])
            
            print("Database indexes created successfully")
            return True
            
        except Exception as e:
            print(f"Error creating indexes: {str(e)}")
            return False
    
    def store_document_metadata(self, document_info, analysis_results):
        """
        Store document metadata and analysis results
        """
        if not self.is_connected():
            return None, "Database not connected"
        
        try:
            # Generate document ID if not provided
            if 'document_id' not in document_info:
                document_info['document_id'] = str(uuid.uuid4())
            
            # Add timestamps
            document_info['created_at'] = datetime.now()
            document_info['updated_at'] = datetime.now()
            
            # Store in documents collection
            document_data = {
                'document_id': document_info['document_id'],
                'original_filename': document_info.get('original_filename'),
                'unique_filename': document_info.get('unique_filename'),
                'file_size': document_info.get('file_size'),
                'upload_time': document_info.get('upload_time'),
                'file_path': document_info.get('file_path'),
                'prediction': analysis_results.get('prediction'),
                'confidence': analysis_results.get('confidence'),
                'risk_level': self._calculate_risk_level(analysis_results),
                'created_at': document_info['created_at'],
                'updated_at': document_info['updated_at']
            }
            
            # Insert or update document
            result = self.db.documents.replace_one(
                {'document_id': document_info['document_id']},
                document_data,
                upsert=True
            )
            
            # Store detailed analysis results
            analysis_data = {
                'document_id': document_info['document_id'],
                'analysis_timestamp': datetime.now(),
                'prediction': analysis_results.get('prediction'),
                'confidence': analysis_results.get('confidence'),
                'method': analysis_results.get('method'),
                'features': analysis_results.get('features'),
                'detailed_results': analysis_results
            }
            
            self.db.analysis_results.replace_one(
                {'document_id': document_info['document_id']},
                analysis_data,
                upsert=True
            )
            
            # Store file in GridFS if provided
            if 'file_path' in document_info and os.path.exists(document_info['file_path']):
                with open(document_info['file_path'], 'rb') as f:
                    file_id = self.fs.put(
                        f,
                        filename=document_info.get('original_filename'),
                        document_id=document_info['document_id'],
                        content_type='application/octet-stream'
                    )
                    document_data['gridfs_id'] = file_id
                    self.db.documents.update_one(
                        {'document_id': document_info['document_id']},
                        {'$set': {'gridfs_id': file_id}}
                    )
            
            return document_info['document_id'], None
            
        except Exception as e:
            return None, f"Error storing document: {str(e)}"
    
    def get_document_by_id(self, document_id):
        """
        Retrieve document by ID
        """
        if not self.is_connected():
            return None, "Database not connected"
        
        try:
            document = self.db.documents.find_one({'document_id': document_id})
            if document:
                # Convert ObjectId to string for JSON serialization
                document['_id'] = str(document['_id'])
                return document, None
            else:
                return None, "Document not found"
                
        except Exception as e:
            return None, f"Error retrieving document: {str(e)}"
    
    def get_analysis_results(self, document_id):
        """
        Retrieve analysis results for a document
        """
        if not self.is_connected():
            return None, "Database not connected"
        
        try:
            results = self.db.analysis_results.find_one({'document_id': document_id})
            if results:
                # Convert ObjectId to string for JSON serialization
                results['_id'] = str(results['_id'])
                return results, None
            else:
                return None, "Analysis results not found"
                
        except Exception as e:
            return None, f"Error retrieving analysis results: {str(e)}"
    
    def list_documents(self, limit=50, skip=0, filters=None):
        """
        List documents with optional filtering
        """
        if not self.is_connected():
            return [], "Database not connected"
        
        try:
            query = {}
            if filters:
                if 'prediction' in filters:
                    query['prediction'] = filters['prediction']
                if 'risk_level' in filters:
                    query['risk_level'] = filters['risk_level']
                if 'date_from' in filters:
                    query['upload_time'] = {'$gte': filters['date_from']}
                if 'date_to' in filters:
                    if 'upload_time' in query:
                        query['upload_time']['$lte'] = filters['date_to']
                    else:
                        query['upload_time'] = {'$lte': filters['date_to']}
            
            documents = list(
                self.db.documents.find(query)
                .sort('upload_time', -1)
                .skip(skip)
                .limit(limit)
            )
            
            # Convert ObjectId to string
            for doc in documents:
                doc['_id'] = str(doc['_id'])
            
            return documents, None
            
        except Exception as e:
            return [], f"Error listing documents: {str(e)}"
    
    def get_document_file(self, document_id):
        """
        Retrieve document file from GridFS
        """
        if not self.is_connected():
            return None, "Database not connected"
        
        try:
            # Find document to get GridFS ID
            document = self.db.documents.find_one({'document_id': document_id})
            if not document or 'gridfs_id' not in document:
                return None, "File not found in database"
            
            # Retrieve file from GridFS
            gridfs_file = self.fs.get(document['gridfs_id'])
            return gridfs_file, None
            
        except Exception as e:
            return None, f"Error retrieving file: {str(e)}"
    
    def delete_document(self, document_id):
        """
        Delete document and all related data
        """
        if not self.is_connected():
            return False, "Database not connected"
        
        try:
            # Get document info for file cleanup
            document = self.db.documents.find_one({'document_id': document_id})
            
            # Delete from collections
            self.db.documents.delete_one({'document_id': document_id})
            self.db.analysis_results.delete_one({'document_id': document_id})
            
            # Delete file from GridFS if exists
            if document and 'gridfs_id' in document:
                try:
                    self.fs.delete(document['gridfs_id'])
                except:
                    pass  # File might already be deleted
            
            # Delete physical file if exists
            if document and 'file_path' in document:
                file_path = document['file_path']
                if os.path.exists(file_path):
                    os.remove(file_path)
            
            return True, None
            
        except Exception as e:
            return False, f"Error deleting document: {str(e)}"
    
    def update_document(self, document_id, updates):
        """
        Update document metadata
        """
        if not self.is_connected():
            return False, "Database not connected"
        
        try:
            updates['updated_at'] = datetime.now()
            
            result = self.db.documents.update_one(
                {'document_id': document_id},
                {'$set': updates}
            )
            
            return result.modified_count > 0, None
            
        except Exception as e:
            return False, f"Error updating document: {str(e)}"
    
    def get_statistics(self):
        """
        Get database statistics
        """
        if not self.is_connected():
            return None, "Database not connected"
        
        try:
            stats = {
                'total_documents': self.db.documents.count_documents({}),
                'total_analyses': self.db.analysis_results.count_documents({}),
                'predictions': {},
                'risk_levels': {},
                'recent_uploads': list(
                    self.db.documents.find({})
                    .sort('upload_time', -1)
                    .limit(10)
                ),
                'storage_info': self.db.command('dbstats')
            }
            
            # Count by prediction
            pipeline = [
                {'$group': {'_id': '$prediction', 'count': {'$sum': 1}}},
                {'$sort': {'count': -1}}
            ]
            for result in self.db.documents.aggregate(pipeline):
                stats['predictions'][result['_id']] = result['count']
            
            # Count by risk level
            pipeline = [
                {'$group': {'_id': '$risk_level', 'count': {'$sum': 1}}},
                {'$sort': {'count': -1}}
            ]
            for result in self.db.documents.aggregate(pipeline):
                stats['risk_levels'][result['_id']] = result['count']
            
            # Convert ObjectId to string for recent uploads
            for doc in stats['recent_uploads']:
                doc['_id'] = str(doc['_id'])
            
            return stats, None
            
        except Exception as e:
            return None, f"Error getting statistics: {str(e)}"
    
    def search_documents(self, search_query, limit=20):
        """
        Search documents by filename or content
        """
        if not self.is_connected():
            return [], "Database not connected"
        
        try:
            # Create text search index if it doesn't exist
            try:
                self.db.documents.create_index([
                    ('original_filename', 'text'),
                    ('prediction', 'text')
                ])
            except:
                pass  # Index might already exist
            
            # Search documents
            query = {
                '$text': {'$search': search_query}
            }
            
            documents = list(
                self.db.documents.find(query, {'score': {'$meta': 'textScore'}})
                .sort([('score', {'$meta': 'textScore'})])
                .limit(limit)
            )
            
            # Convert ObjectId to string
            for doc in documents:
                doc['_id'] = str(doc['_id'])
            
            return documents, None
            
        except Exception as e:
            return [], f"Error searching documents: {str(e)}"
    
    def export_data(self, output_path, format='json'):
        """
        Export database data to file
        """
        if not self.is_connected():
            return False, "Database not connected"
        
        try:
            # Get all documents with analysis results
            pipeline = [
                {
                    '$lookup': {
                        'from': 'analysis_results',
                        'localField': 'document_id',
                        'foreignField': 'document_id',
                        'as': 'analysis'
                    }
                }
            ]
            
            documents = list(self.db.documents.aggregate(pipeline))
            
            # Convert ObjectId to string
            for doc in documents:
                doc['_id'] = str(doc['_id'])
                for analysis in doc.get('analysis', []):
                    analysis['_id'] = str(analysis['_id'])
            
            # Export based on format
            if format.lower() == 'json':
                with open(output_path, 'w') as f:
                    json.dump(documents, f, indent=2, default=str)
            
            elif format.lower() == 'csv':
                import pandas as pd
                df = pd.DataFrame(documents)
                df.to_csv(output_path, index=False)
            
            return True, None
            
        except Exception as e:
            return False, f"Error exporting data: {str(e)}"
    
    def _calculate_risk_level(self, analysis_results):
        """
        Calculate risk level from analysis results
        """
        prediction = analysis_results.get('prediction', 'unknown')
        confidence = analysis_results.get('confidence', 0.0)
        
        if prediction == 'authentic' and confidence > 0.8:
            return 'low'
        elif prediction == 'authentic' and confidence > 0.6:
            return 'medium'
        elif prediction == 'suspicious':
            return 'high'
        elif prediction == 'fake':
            return 'critical'
        else:
            return 'unknown'
    
    def close(self):
        """Close database connection"""
        if self.client:
            self.client.close()
