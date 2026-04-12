public with sharing class SecurityDashboardController {
    @AuraEnabled(cacheable=false)
    public static List<Security_Alert__c> getLatestAlerts() {
        Datetime cutoff = Datetime.now().addMinutes(-10);
        return [
            SELECT Id, Camera_ID__c, Location__c, Confidence__c, Status__c, Threat_Type__c, Weapon__c ,Video_ID__c
            FROM Security_Alert__c
            WHERE CreatedDate >= :cutoff
            WITH SECURITY_ENFORCED
            ORDER BY CreatedDate DESC
        ];
    }


    @AuraEnabled
    public static void updateAlertStatus(Id alertId, String status) {
        Security_Alert__c alert = [
            SELECT Id, Status__c 
            FROM Security_Alert__c 
            WHERE Id = :alertId 
            LIMIT 1
        ];
        
        alert.Status__c = status;

        if(status == 'Acknowledged'){
            alert.Acknowledged_Time__c = System.now();
        }

        update alert;
    }
    @AuraEnabled(cacheable=true)
    public static List<User> getPatrolUsers() {
        return [
            SELECT Id, Name 
            FROM User 
            WHERE Profile.Name = 'Standard Platform User' AND IsActive = true
        ];
    }
    @AuraEnabled
    public static void assignAndAcknowledge(Id alertId, Id userId) {
        Security_Alert__c alert = [
            SELECT Id, Status__c
            FROM Security_Alert__c
            WHERE Id = :alertId
            LIMIT 1
        ];

        alert.Status__c = 'Acknowledged';
        alert.Assigned_To__c = userId;
        alert.Acknowledged_Time__c = System.now();

        update alert;
    }
}
