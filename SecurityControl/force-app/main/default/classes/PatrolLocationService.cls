public with sharing class PatrolLocationService {
    
    @AuraEnabled(cacheable=false)
    public static List<Map<String, Object>> getPatrolUsersWithLocation() {
        Map<String, String> locFields = getUserLocationFieldNames();
        if (locFields.get('lat') == null || locFields.get('lng') == null) {
            return new List<Map<String, Object>>();
        }
        
        String query = 'SELECT Id, Name, ' + locFields.get('lat') + ', ' + locFields.get('lng') +
            ' FROM User WHERE Profile.Name = \'Standard Platform User\' AND IsActive = true ORDER BY Name';
        List<SObject> patrolUsers = Database.query(query);
        
        List<Map<String, Object>> patrolData = new List<Map<String, Object>>();
        for (SObject userRecord : patrolUsers) {
            patrolData.add(new Map<String, Object>{
                'id' => String.valueOf(userRecord.get('Id')),
                'name' => String.valueOf(userRecord.get('Name')),
                'latitude' => (Decimal) userRecord.get(locFields.get('lat')),
                'longitude' => (Decimal) userRecord.get(locFields.get('lng'))
            });
        }
        
        return patrolData;
    }
    
    @AuraEnabled(cacheable=false)
    public static Id assignAlertToNearestPatrol(Id alertId) {
        Security_Alert__c alert = [
            SELECT Id, Latitude__c, Longitude__c, Assigned_To__c, Status__c
            FROM Security_Alert__c
            WHERE Id = :alertId
            LIMIT 1
        ];
        
        if (alert.Latitude__c == null || alert.Longitude__c == null) {
            return null;
        }
        
        List<Map<String, Object>> patrolUsers = getPatrolUsersWithLocation();
        if (patrolUsers.isEmpty()) {
            return null;
        }
        
        Id nearestPatrolId = findNearestPatrol(alert.Latitude__c, alert.Longitude__c, patrolUsers);
        if (nearestPatrolId != null) {
            alert.Assigned_To__c = nearestPatrolId;
            alert.Assigned_Time__c = System.now();
            update alert;
        }
        
        return nearestPatrolId;
    }
    
    @AuraEnabled(cacheable=false)
    public static void updatePatrolLocation(Id userId, Decimal latitude, Decimal longitude) {
        Map<String, String> locFields = getUserLocationFieldNames();
        if (locFields.get('lat') == null || locFields.get('lng') == null) {
            return;
        }
        
        User patrolUser = [SELECT Id FROM User WHERE Id = :userId LIMIT 1];
        patrolUser.put(locFields.get('lat'), latitude);
        patrolUser.put(locFields.get('lng'), longitude);
        update patrolUser;
    }
    
    @AuraEnabled(cacheable=true)
    public static Id findNearestPatrolForLocation(Decimal alertLat, Decimal alertLng) {
        List<Map<String, Object>> patrolUsers = getPatrolUsersWithLocation();
        return findNearestPatrol(alertLat, alertLng, patrolUsers);
    }
    
    private static Map<String, String> getUserLocationFieldNames() {
        Map<String, Schema.SObjectField> fields = Schema.SObjectType.User.fields.getMap();
        Map<String, String> result = new Map<String, String>{'lat' => null, 'lng' => null};
        List<String> latCandidates = new List<String>{'Patrol_Latitude__c', 'Latitude__c', 'Latitude'};
        List<String> lngCandidates = new List<String>{'Patrol_Longitude__c', 'Longitude__c', 'Longitude'};
        
        for (String fieldName : latCandidates) {
            if (fields.containsKey(fieldName)) {
                result.put('lat', fieldName);
                break;
            }
        }
        for (String fieldName : lngCandidates) {
            if (fields.containsKey(fieldName)) {
                result.put('lng', fieldName);
                break;
            }
        }
        
        return result;
    }
    
    private static Double calculateDistance(Decimal lat1, Decimal lng1, Decimal lat2, Decimal lng2) {
        Double earthRadiusKm = 6371;
        Double dLat = (lat2 - lat1) * Math.PI / 180;
        Double dLng = (lng2 - lng1) * Math.PI / 180;
        Double a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
                   Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) *
                   Math.sin(dLng / 2) * Math.sin(dLng / 2);
        Double c = 2 * Math.asin(Math.sqrt(a));
        return earthRadiusKm * c;
    }
    
    private static Id findNearestPatrol(Decimal alertLat, Decimal alertLng, List<Map<String, Object>> patrolUsers) {
        Double minDistance = Double.valueOf('1.7976931348623157E+308');
        Id nearestPatrolId;
        
        for (Map<String, Object> patrol : patrolUsers) {
            Decimal lat = (Decimal) patrol.get('latitude');
            Decimal lng = (Decimal) patrol.get('longitude');
            if (lat != null && lng != null) {
                Double distance = calculateDistance(alertLat, alertLng, lat, lng);
                if (distance < minDistance) {
                    minDistance = distance;
                    nearestPatrolId = (Id) patrol.get('id');
                }
            }
        }
        
        return nearestPatrolId;
    }
}