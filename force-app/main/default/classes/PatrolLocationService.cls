public with sharing class PatrolLocationService {
    
    @AuraEnabled(cacheable=false)
    public static List<Map<String, Object>> getPatrolUsersWithLocation() {
        List<User> patrolUsers = [
            SELECT Id, Name, Latitude, Longitude
            FROM User
            WHERE Profile.Name = 'Standard Platform User'
                AND IsActive = true
            ORDER BY Name
        ];
        
        List<Map<String, Object>> patrolData = new List<Map<String, Object>>();
        for (User user : patrolUsers) {
            patrolData.add(new Map<String, Object>{
                'id' => user.Id,
                'name' => user.Name,
                'latitude' => user.Latitude,
                'longitude' => user.Longitude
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
        
        List<User> patrolUsers = [
            SELECT Id, Name, Latitude, Longitude
            FROM User
            WHERE Profile.Name = 'Standard Platform User'
                AND IsActive = true
            ORDER BY Name
        ];
        
        if (patrolUsers.isEmpty() || alert.Latitude__c == null || alert.Longitude__c == null) {
            return null;
        }
        
        Id nearestPatrolId = findNearestPatrol(
            alert.Latitude__c,
            alert.Longitude__c,
            patrolUsers
        );
        
        if (nearestPatrolId != null) {
            alert.Assigned_To__c = nearestPatrolId;
            alert.Assigned_Time__c = System.now();
            update alert;
        }
        
        return nearestPatrolId;
    }
    
    @AuraEnabled(cacheable=false)
    public static void updatePatrolLocation(Id userId, Decimal latitude, Decimal longitude) {
        User patrolUser = [
            SELECT Id, Latitude, Longitude
            FROM User
            WHERE Id = :userId
            LIMIT 1
        ];
        
        patrolUser.Latitude = latitude;
        patrolUser.Longitude = longitude;
        update patrolUser;
    }
    
    // Calculate distance using Haversine formula
    private static Double calculateDistance(Decimal lat1, Decimal lng1, Decimal lat2, Decimal lng2) {
        Double earthRadiusKm = 6371;
        
        Double dLat = (lat2 - lat1) * Math.PI / 180;
        Double dLng = (lng2 - lng1) * Math.PI / 180;
        
        Double a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
                   Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) *
                   Math.sin(dLng / 2) * Math.sin(dLng / 2);
        
        Double c = 2 * Math.asin(Math.sqrt(a));
        Double distance = earthRadiusKm * c;
        
        return distance;
    }
    
    private static Id findNearestPatrol(Decimal alertLat, Decimal alertLng, List<User> patrolUsers) {
        Double minDistance = Double.MAX_VALUE;
        Id nearestPatrolId = null;
        
        for (User user : patrolUsers) {
            if (user.Latitude != null && user.Longitude != null) {
                Double distance = calculateDistance(alertLat, alertLng, user.Latitude, user.Longitude);
                
                if (distance < minDistance) {
                    minDistance = distance;
                    nearestPatrolId = user.Id;
                }
            }
        }
        
        return nearestPatrolId;
    }
}
