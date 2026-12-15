

\# TCS - Shared Development Contracts



All team members must follow these interfaces.

Do not change field names without team discussion.



\## 1. Frontend <-> Backend



Endpoint: POST /api/transactions



Request:

{

&#x20; "id": 107,

&#x20; "amount": 75000,

&#x20; "category": "Business",

&#x20; "description": "Business payment"

}



Response:

{

&#x20; "success": true,

&#x20; "transaction\_id": 107,

&#x20; "status": "RECEIVED"

}



\## 2. Backend <-> AI Agent



Module: ai\_agent/agent.py



Function:

analyze\_transaction(transaction\_data)



Expected output:

{

&#x20; "risk\_level": "HIGH",

&#x20; "suspicious": true,

&#x20; "reason": "Unusual transaction amount",

&#x20; "recommendation": "Manual verification required"

}



\## 3. Backend <-> Database



Module: database/db.py



Functions:

\- insert\_transaction(data)

\- get\_transaction(transaction\_id)

\- update\_transaction(transaction\_id, data)

\- save\_investigation(result)

\- get\_investigation(transaction\_id)



\## 4. Backend <-> n8n



Webhook:

POST /webhook/investigate



Request:

{

&#x20; "transaction\_id": 107

}



Response:

{

&#x20; "success": true,

&#x20; "status": "COMPLETED"

}



\## 5. Development Rules



1\. Each member works on their assigned branch.

2\. Use mock data until integration.

3\. Follow the agreed function names and JSON fields.

4\. Do not modify another member's module without discussion.

5\. Push changes to your own branch.

6\. Merge into main through Pull Requests.



