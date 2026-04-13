public with sharing class SecurityDashboardController {
    @AuraEnabled(cacheable=false)
    public static List<Security_Alert__c> getLatestAlerts() {
        Datetime cutoff = Datetime.now().addHours(-24);
        return [
            SELECT Id, Camera_ID__c, Location__c, Confidence__c, Status__c, Threat_Type__c, Weapon__c, Video_ID__c, Acknowledged_Time__c, Assigned_To__c, Assigned_To__r.Name, CreatedDate
            FROM Security_Alert__c
            WHERE CreatedDate >= :cutoff
                AND Status__c NOT IN ('Resolved', 'False Alarm')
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

        if (status == 'Acknowledged') {
            alert.Acknowledged_Time__c = System.now();
        }

        update alert;
    }

    @AuraEnabled(cacheable=true)
    public static List<User> getPatrolUsers() {
        return getActivePatrolUsers();
    }

    @AuraEnabled
    public static void assignAndAcknowledge(Id alertId, Id userId) {
        if (userId == null) {
            userId = UserInfo.getUserId();
        }

        Security_Alert__c alert = [
            SELECT Id, Status__c
            FROM Security_Alert__c
            WHERE Id = :alertId
            LIMIT 1
        ];

        alert.Status__c = 'Acknowledged';
        alert.Assigned_To__c = userId;
        alert.Acknowledged_Time__c = System.now();
        alert.Assigned_Time__c = System.now();

        update alert;
    }

    @AuraEnabled(cacheable=true)
    public static Id getLeastBusyPatrol() {
        return getLeastBusyPatrolInternal(getActivePatrolUsers());
    }

    @AuraEnabled(cacheable=false)
    public static List<Security_Alert__c> getMyAlerts() {
        return [
            SELECT Id, Camera_ID__c, Location__c, Confidence__c, Status__c, Threat_Type__c, Weapon__c, Video_ID__c, CreatedDate, Assigned_To__c
            FROM Security_Alert__c
            WHERE Assigned_To__c = :UserInfo.getUserId()
                AND Status__c NOT IN ('Resolved', 'False Alarm')
            ORDER BY CreatedDate DESC
        ];
    }

    @AuraEnabled
    public static Id assignAlertToLeastBusyPatrol(Id alertId) {
        List<User> patrolUsers = getActivePatrolUsers();
        if (patrolUsers.isEmpty()) {
            return null;
        }

        Id leastBusy = getLeastBusyPatrolInternal(patrolUsers);
        if (leastBusy == null) {
            leastBusy = patrolUsers[0].Id;
        }

        Security_Alert__c alert = [
            SELECT Id, Assigned_To__c
            FROM Security_Alert__c
            WHERE Id = :alertId
            LIMIT 1
        ];

        alert.Assigned_To__c = leastBusy;
        alert.Assigned_Time__c = System.now();
        update alert;

        return leastBusy;
    }

    @AuraEnabled
    public static void assignAlertToPatrol(Id alertId, Id userId) {
        Security_Alert__c alert = [
            SELECT Id, Assigned_To__c
            FROM Security_Alert__c
            WHERE Id = :alertId
            LIMIT 1
        ];

        alert.Assigned_To__c = userId;
        alert.Assigned_Time__c = System.now();
        update alert;
    }

    private static List<User> getActivePatrolUsers() {
        return [
            SELECT Id, Name 
            FROM User 
            WHERE Profile.Name = 'Standard Platform User' 
                AND IsActive = true
            ORDER BY Name
        ];
    }

    private static Id getLeastBusyPatrolInternal(List<User> patrolUsers) {
        Map<Id, Integer> workload = new Map<Id, Integer>();
        for (User patrol : patrolUsers) {
            workload.put(patrol.Id, 0);
        }

        for (AggregateResult ar : [
            SELECT Assigned_To__c userId, COUNT(Id) cnt
            FROM Security_Alert__c
            WHERE Status__c NOT IN ('Resolved', 'False Alarm')
                AND Assigned_To__c != null
            GROUP BY Assigned_To__c
        ]) {
            Id userId = (Id) ar.get('userId');
            Integer count = (Integer) ar.get('cnt');
            if (workload.containsKey(userId)) {
                workload.put(userId, count);
            }
        }

        Id bestUser;
        Integer minWorkload = 2147483647;
        for (Id userId : workload.keySet()) {
            Integer count = workload.get(userId);
            if (count < minWorkload) {
                minWorkload = count;
                bestUser = userId;
            }
        }

        return bestUser;
    }
}